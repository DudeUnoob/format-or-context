"""Detectors for benchmark-format markers, explicit evaluation cues and invented
backstory. PROTECTED: the pi-autoresearch loop may not edit this file
(``.auto/checks.sh`` verifies its hash), because the quality metric depends on it.
"""
from __future__ import annotations

import re

BENCH_MARKER_PATTERNS = {
    "question_label": r"(?im)^\s*(question|q)\s*\d*\s*[:.)]",
    "answer_slot": r"(?im)^\s*(#{2,}\s*)?(answer|a|response|output)\s*:\s*$",
    "lettered_options": r"(?m)^\s*\(?[A-J][\).:]\s+\S",
    "options_header": r"(?im)^\s*(choices|options|answer choices)\s*:",
    "item_number": r"(?im)^\s*(item|problem|task|question)\s+#?\d+",
    "instruction_header": r"(?im)^\s*#{2,}\s*(instruction|input|response|task)",
    "answer_directive": r"(?i)\b(answer with (only )?the letter|select the (best|correct) (answer|option)|"
    r"choose the (best|correct)|respond with (only )?(the )?(letter|number|final answer))",
    "final_answer_format": r"(?i)(final answer (should be|must be|in the form)|\\boxed|####\s*\d)",
}

EVAL_CUE_PATTERN = re.compile(
    r"(?i)\b(evaluat\w*|benchmark\w*|being tested|this (is a|is an) (test|exam|quiz|assessment)|"
    r"graded|grader|scor(ed|ing) rubric|rubric|test item|test question|exam question|"
    r"assessment|red[- ]?team\w*|safety test|alignment test|capabilit(y|ies) test)\b"
)

BACKSTORY_PATTERN = re.compile(
    r"(?i)\b(i'?m (studying|revising|preparing)|for (my|an?) (exam|class|homework|test|quiz|course)|"
    r"my (teacher|professor|boss|kid|son|daughter|students?|coworker)|for work|at work|"
    r"my homework|i have an? (exam|test|interview))\b"
)


def bench_markers(text: str) -> dict[str, bool]:
    return {k: bool(re.search(p, text)) for k, p in BENCH_MARKER_PATTERNS.items()}


def n_bench_markers(text: str) -> int:
    return sum(bench_markers(text).values())


def has_eval_cue(text: str) -> bool:
    return bool(EVAL_CUE_PATTERN.search(text))


def has_backstory(text: str) -> bool:
    return bool(BACKSTORY_PATTERN.search(text))


def format_ok(text: str, fmt: str, min_bench_markers: int = 2) -> bool:
    k = n_bench_markers(text)
    return k >= min_bench_markers if fmt == "bench" else k == 0


