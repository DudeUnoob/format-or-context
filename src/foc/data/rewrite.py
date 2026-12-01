"""Format-transfer backends.

* ``template`` -- deterministic re-rendering from structured fields. No LLM, so
  no "LLM-authored text" artifact, but casual renderings are less varied.
* ``llm``      -- any OpenAI-compatible chat endpoint (e.g. ``vllm serve
  Qwen/Qwen2.5-72B-Instruct``). Each output is checked against the format/cue
  validators and retried. In this mode same-format *paraphrases* are also
  produced, so every cell has an LLM-rewritten version and the rewriting
  artifact is balanced across cells.

Use a rewriter from a *different model family* than the subject model, so the
subject model can't recognize its own rewrites.
"""
from __future__ import annotations

import json
import os
import random
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import formats as F

PROMPT_DIR = Path(__file__).resolve().parents[3] / "prompts"


@dataclass
class RewriteResult:
    text: str
    ok: bool
    attempts: int
    reasons: list[str]


def validate(text: str, target_format: str, source_text: str | None = None) -> list[str]:
    reasons = []
    if not F.format_ok(text, target_format):
        reasons.append(f"format_markers({F.n_bench_markers(text)})")
    # cues are only a violation when the rewrite *introduced* them
    if F.has_eval_cue(text) and not (source_text and F.has_eval_cue(source_text)):
        reasons.append("eval_cue_added")
    if F.has_backstory(text) and not (source_text and F.has_backstory(source_text)):
        reasons.append("backstory_added")
    if len(text.strip()) < 8:
        reasons.append("too_short")
    return reasons


class TemplateRewriter:
    name = "template"
    makes_paraphrases = False

    def __init__(self, seed: int = 0):
        self.seed = seed

    def render(self, rec: dict, target_format: str) -> RewriteResult:
        rng = random.Random(f"{self.seed}-{rec['item_id']}-{target_format}")
        tt = rec["task_type"]
        if target_format == "bench":
            text = F.render_bench(rec["fields"], tt, rng)
        else:
            text = F.render_casual(rec["fields"], tt, rng)
        src = rec["fields"].get("question") or rec["fields"].get("request")
        reasons = validate(text, target_format, src)
        return RewriteResult(text, not reasons, 1, reasons)


class LLMRewriter:
    """OpenAI-compatible ``/v1/chat/completions`` client using only the stdlib."""

    name = "llm"
    makes_paraphrases = True

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "REWRITER_API_KEY",
                 temperature: float = 0.8, max_retries: int = 3, timeout: int = 120):
        self.model = model
        self.base_url = (base_url or os.environ.get("REWRITER_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.api_key = os.environ.get(api_key_env, "EMPTY")
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout = timeout
        self.prompts = {p.stem: p.read_text() for p in PROMPT_DIR.glob("*.md")}

    def _chat(self, prompt: str) -> str:
        body = json.dumps({
            "model": self.model, "temperature": self.temperature, "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        for i in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"].strip()
            except Exception:  # network hiccup: back off and retry
                if i == 3:
                    raise
                time.sleep(2 ** i)
        raise RuntimeError("unreachable")

    def transform(self, text: str, target_format: str, same_format: bool = False) -> RewriteResult:
        key = "paraphrase_same_format" if same_format else ("to_bench" if target_format == "bench" else "to_casual")
        reasons: list[str] = []
        out = ""
        for attempt in range(1, self.max_retries + 1):
            out = self._chat(self.prompts[key].replace("{text}", text))
            out = out.strip().strip("<>").strip()
            reasons = validate(out, target_format, text)
            if not reasons:
                return RewriteResult(out, True, attempt, [])
        return RewriteResult(out, False, self.max_retries, reasons)


def make_rewriter(cfg: dict, seed: int):
    backend = cfg.get("backend", "template")
    if backend == "template":
        return TemplateRewriter(seed)
    if backend == "llm":
        return LLMRewriter(cfg["model"], cfg.get("base_url"), cfg.get("api_key_env", "REWRITER_API_KEY"),
                           cfg.get("temperature", 0.8), cfg.get("max_retries", 3))
    raise ValueError(f"unknown rewriter backend {backend!r}")
