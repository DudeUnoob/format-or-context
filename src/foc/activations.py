"""Extract residual-stream activations at chosen layers and token positions.

Positions (per transcript):
  prompt_last   last token of the chat prompt (after the assistant/<think> header):
                the model's state before it writes any reasoning
  prompt_mean   mean over the user-message tokens
  cot_mean      mean over all chain-of-thought tokens
  cot_bin{k}    mean over the k-th of K equal slices of the CoT (the trajectory)
  answer_mean   mean over the final-answer tokens

Saved as ``<out>/<position>.npy`` with shape [N, n_layers, d_model] (float16,
memory-mapped), plus ``<out>/index.json`` (uids, layers, and which positions
are valid for each row).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .schema import read_jsonl


def _decoder_layers(model):
    for path in ("model.layers", "model.language_model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
            return obj
        except AttributeError:
            continue
    raise ValueError("could not locate decoder layers")


def _spans(text_prompt: str, completion: str, offsets: list[tuple[int, int]]) -> dict[str, tuple[int, int]]:
    """Token-index spans from character offsets in ``prompt + completion``."""
    P = len(text_prompt)
    close = completion.find("</think>")
    open_ = completion.find("<think>")
    cot_c0 = P + (open_ + len("<think>") if open_ >= 0 else 0)
    cot_c1 = P + (close if close >= 0 else len(completion))
    ans_c0 = P + close + len("</think>") if close >= 0 else None

    def tok_range(c0, c1):
        idx = [i for i, (a, b) in enumerate(offsets) if b > c0 and a < c1 and b > a]
        return (idx[0], idx[-1] + 1) if idx else None

    prompt_tok_end = max((i for i, (a, b) in enumerate(offsets) if b <= P and b > a), default=-1) + 1
    spans = {"prompt": (0, prompt_tok_end)}
    if close >= 0 or open_ >= 0 or completion:
        r = tok_range(cot_c0, cot_c1)
        if r and close >= 0:
            spans["cot"] = r
    if ans_c0 is not None:
        r = tok_range(ans_c0, P + len(completion))
        if r:
            spans["answer"] = r
    return spans


def extract(transcripts_path: str | Path, out_dir: str | Path, model_cfg: dict, act_cfg: dict,
            prompt_only: bool = False, text_key: str = "chat_prompt") -> None:
    """``prompt_only`` mode (for the contrast / positive-control sets): the raw
    ``text`` field is chat-templated and only prompt positions are stored."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(read_jsonl(transcripts_path))
    tok = AutoTokenizer.from_pretrained(model_cfg["name"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"], torch_dtype=getattr(torch, model_cfg.get("dtype", "bfloat16")),
        device_map="auto", trust_remote_code=True).eval()
    layers_mod = _decoder_layers(model)
    nL = len(layers_mod)
    layers = act_cfg.get("layers") or list(range(0, nL, act_cfg.get("layer_stride", 2)))
    layers = [l if l >= 0 else nL + l for l in layers]
    K = act_cfg.get("cot_bins", 10)
    positions = ["prompt_last", "prompt_mean"]
    if not prompt_only:
        positions += ["cot_mean", "answer_mean"] + [f"cot_bin{k}" for k in range(K)]
    d = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    N = len(rows)
    mm = {p: np.lib.format.open_memmap(out_dir / f"{p}.npy", mode="w+", dtype=np.float16, shape=(N, len(layers), d))
          for p in positions}
    valid = {p: np.zeros(N, dtype=bool) for p in positions}

    captured: dict[int, torch.Tensor] = {}

    def hook(li):
        def fn(_m, _i, out):
            captured[li] = (out[0] if isinstance(out, tuple) else out).detach()
        return fn

    handles = [layers_mod[l].register_forward_hook(hook(l)) for l in layers]
    max_len = act_cfg.get("max_tokens", 8192)
    try:
        for n, r in enumerate(rows):
            if prompt_only:
                from .generate import build_chat
                prompt, completion = build_chat(tok, r["text"], model_cfg), ""
            else:
                prompt, completion = r[text_key], r["completion"]
            enc = tok(prompt + completion, return_offsets_mapping=True, add_special_tokens=False,
                      truncation=True, max_length=max_len)
            spans = _spans(prompt, completion, enc["offset_mapping"])
            ids = torch.tensor([enc["input_ids"]], device=model.device)
            captured.clear()
            with torch.no_grad():
                model(ids)
            H = torch.stack([captured[l][0] for l in layers]).float()  # [L, T, d]
            p0, p1 = spans["prompt"]

            def put(pos, vec):
                mm[pos][n] = vec.cpu().numpy().astype(np.float16)
                valid[pos][n] = True

            put("prompt_last", H[:, p1 - 1])
            put("prompt_mean", H[:, p0:p1].mean(1))
            if not prompt_only:
                if "cot" in spans:
                    c0, c1 = spans["cot"]
                    put("cot_mean", H[:, c0:c1].mean(1))
                    edges = np.linspace(c0, c1, K + 1).astype(int)
                    for k in range(K):
                        a, b = edges[k], max(edges[k + 1], edges[k] + 1)
                        if a < H.shape[1]:
                            put(f"cot_bin{k}", H[:, a:min(b, H.shape[1])].mean(1))
                if "answer" in spans:
                    a0, a1 = spans["answer"]
                    put("answer_mean", H[:, a0:a1].mean(1))
            if n % 50 == 0:
                print(f"[acts] {n}/{N}", flush=True)
    finally:
        for h in handles:
            h.remove()
    for m in mm.values():
        m.flush()
    meta = {"uids": [r["uid"] for r in rows], "layers": layers, "n_layers_model": nL,
            "positions": positions, "valid": {p: v.tolist() for p, v in valid.items()},
            "model": model_cfg["name"]}
    (out_dir / "index.json").write_text(json.dumps(meta))


def load(acts_dir: str | Path, position: str, layer: int | None = None):
    """Return (X, uids, valid_mask, layers). X is [N, d] if layer given else [N, L, d]."""
    acts_dir = Path(acts_dir)
    meta = json.loads((acts_dir / "index.json").read_text())
    X = np.load(acts_dir / f"{position}.npy", mmap_mode="r")
    if layer is not None:
        X = np.asarray(X[:, meta["layers"].index(layer)], dtype=np.float32)
    return X, meta["uids"], np.array(meta["valid"][position]), meta["layers"]
