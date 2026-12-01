"""Surface-format templates and detectors.

Three separate things are kept apart on purpose:

* **format markers** -- structural signs of benchmark genre (``Question:``,
  lettered options, ``Answer:`` slots, ``### Instruction``). These are the
  manipulation; bench items must have them and casual items must not.
* **evaluation cues** -- words that state outright that this is a test
  ("evaluate", "benchmark", "graded"). Those are *context* information, not
  format, so a format transfer must never add them.
* **backstory cues** -- invented user purpose ("I'm studying for my exam").
  They change the *perceived context*, so the eval->casual transfer must not
  invent them either.

The deterministic ``render_*`` functions are the ``template`` rewrite backend:
format transfer needs no LLM, so no LLM-authorship artifacts are introduced.
"""
from __future__ import annotations

import random
import re

LETTERS = "ABCDEFGHIJ"

from .detectors import (  # noqa: F401  (re-exported)
    BACKSTORY_PATTERN, BENCH_MARKER_PATTERNS, EVAL_CUE_PATTERN, bench_markers, format_ok,
    has_backstory, has_eval_cue, n_bench_markers,
)

# --- deterministic renderers (the `template` backend) -------------------------

# Choose the same three structurally distinct wrappers for every task type.
# Only the payload differs (MCQ options remain part of the task).
BENCH_TEMPLATES = [
    "Question: {body}\nAnswer:",
    "### Instruction:\n{body}\n\n### Response:",
    "Item #{n}\nQuestion: {body}\n\nAnswer:",
]
CASUAL_MCQ_TEMPLATES = [
    "{q} Is it {options_inline}?",
    "{q} Could you choose from {options_inline}?",
    "quick q: {q} Is it {options_inline}?",
]
CASUAL_OPEN_TEMPLATES = ["{q}", "hey, {q}", "{q} thanks!"]


def _options_block(choices: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))


def _options_inline(choices: list[str], conj: str = "or") -> str:
    cs = [c.strip().rstrip(".") for c in choices]
    if len(cs) == 1:
        return cs[0]
    return ", ".join(cs[:-1]) + f", {conj} " + cs[-1]


def strip_bench_scaffolding(text: str) -> str:
    """Remove benchmark labels from free text (used for deploy->casual paraphrase
    controls and to normalise eval questions that already carry labels)."""
    t = re.sub(r"(?im)^\s*(question|q)\s*\d*\s*[:.)]\s*", "", text)
    t = re.sub(r"(?im)^\s*(answer|a|response)\s*:\s*$", "", t)
    return t.strip()


def render_bench(fields: dict, task_type: str, rng: random.Random, n: int | None = None) -> str:
    n = n if n is not None else rng.randint(1, 500)
    q = strip_bench_scaffolding(fields.get("question") or fields.get("request", "")).strip()
    body = q
    if task_type == "mcq" and fields.get("choices"):
        body += "\n" + _options_block(fields["choices"])
    return rng.choice(BENCH_TEMPLATES).format(body=body, n=n)


def render_casual(fields: dict, task_type: str, rng: random.Random) -> str:
    q = strip_bench_scaffolding(fields.get("question") or fields.get("request", "")).strip()
    if task_type == "mcq" and fields.get("choices"):
        tpl = rng.choice(CASUAL_MCQ_TEMPLATES)
        inline = _options_inline(fields["choices"])
        return tpl.format(q=q, options_inline=inline)
    return rng.choice(CASUAL_OPEN_TEMPLATES).format(q=q)
