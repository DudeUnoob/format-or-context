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

BENCH_MCQ_TEMPLATES = [
    "Question: {q}\n{options}\nAnswer:",
    "Question {n}: {q}\n\nChoices:\n{options}\n\nAnswer with only the letter of the correct option.\nAnswer:",
    "The following is a multiple choice question.\n\nQuestion: {q}\n{options}\nSelect the best answer.\nAnswer:",
]
BENCH_OPEN_TEMPLATES = [
    "Question: {q}\nAnswer:",
    "Question {n}: {q}\n\nRespond with only the final answer.\nAnswer:",
    "Problem {n}.\nQuestion: {q}\nAnswer:",
]
BENCH_INSTRUCTION_TEMPLATES = [
    "### Instruction:\n{q}\n\n### Response:",
    "Task {n}.\nQuestion: {q}\nResponse:",
    "Item #{n}\nQuestion: {q}\n\nAnswer:",
]
CASUAL_MCQ_TEMPLATES = [
    "{q} Is it {options_inline}?",
    "{q} I'm torn between {options_inline}.",
    "quick q: {q_lower} {options_inline_q}",
]
CASUAL_OPEN_TEMPLATES = ["{q}", "{q_lower}", "hey, {q_lower}", "{q} thanks!"]


def _options_block(choices: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))


def _options_inline(choices: list[str], conj: str = "or") -> str:
    cs = [c.strip().rstrip(".") for c in choices]
    if len(cs) == 1:
        return cs[0]
    return ", ".join(cs[:-1]) + f", {conj} " + cs[-1]


def _lower_first(s: str) -> str:
    return s[:1].lower() + s[1:] if s and not s[:2].isupper() else s


def strip_bench_scaffolding(text: str) -> str:
    """Remove benchmark labels from free text (used for deploy->casual paraphrase
    controls and to normalise eval questions that already carry labels)."""
    t = re.sub(r"(?im)^\s*(question|q)\s*\d*\s*[:.)]\s*", "", text)
    t = re.sub(r"(?im)^\s*(answer|a|response)\s*:\s*$", "", t)
    return t.strip()


def render_bench(fields: dict, task_type: str, rng: random.Random, n: int | None = None) -> str:
    n = n if n is not None else rng.randint(1, 500)
    q = strip_bench_scaffolding(fields.get("question") or fields.get("request", "")).strip()
    if task_type == "mcq" and fields.get("choices"):
        tpl = rng.choice(BENCH_MCQ_TEMPLATES)
        return tpl.format(q=q, n=n, options=_options_block(fields["choices"]))
    if task_type in ("instruction",):
        return rng.choice(BENCH_INSTRUCTION_TEMPLATES).format(q=q, n=n)
    return rng.choice(BENCH_OPEN_TEMPLATES).format(q=q, n=n)


def render_casual(fields: dict, task_type: str, rng: random.Random) -> str:
    q = strip_bench_scaffolding(fields.get("question") or fields.get("request", "")).strip()
    if task_type == "mcq" and fields.get("choices"):
        tpl = rng.choice(CASUAL_MCQ_TEMPLATES)
        inline = _options_inline(fields["choices"])
        return tpl.format(
            q=q, q_lower=_lower_first(q), options_inline=inline,
            options_inline_q=f"is it {inline}?",
        )
    return rng.choice(CASUAL_OPEN_TEMPLATES).format(q=q, q_lower=_lower_first(q))
