# Autoresearch: maximize 2x2 design quality (format ⟂ context)

## Objective
Build the cleanest possible context × format prompt set: evaluation items rewritten as everyday
chat messages, and everyday chat requests rewritten as benchmark items, so that **format and
context are decorrelated**. The science downstream (probes on a reasoning model) is only as good
as this manipulation. This loop optimizes the *dataset*, **never** probe or model results.

Workload: `foc build` + `foc quality` on `configs/autoresearch.yaml` (defaults to the offline seed
pools + template rewriter). This pilot is capped at **five native measurements including the
baseline**, with `dataset.splits: [train, dev]` applied before matching/rendering using the existing
content-id split. Do not change sources, backend, split assignment, metric or workload mid-pilot.
Real-source/LLM work requires separate authorization and a newly frozen development baseline.

## Metrics
- **Primary**: `design_quality` (unitless 0–1, higher is better)
  = marker_compliance × cue_clean × content_preservation × mean(format_separability, context_unleakiness)
- **Secondary** (monitor, don't trade away):
  - `context_surface_auc_xfmt`: surface classifier predicting *context* trained on one format, tested on the other. Target → 0.5.
  - `content_preservation`: must stay ≥ 0.9; a rewrite that drops content is not a format change.
  - `cue_clean`: must stay 1.0; never add "test/evaluation/graded" words or invented backstory.
  - `cell_balance`: ≥ 0.9.
  - `n_items`: must not shrink by more than 10% vs. baseline (don't "win" by deleting hard items).

## How to Run
`./.auto/measure.sh` — prints `METRIC name=number` lines.

## Files in Scope
- `src/foc/data/formats.py` — benchmark / casual templates and renderers
- `src/foc/data/build.py` — pool filtering, topic matching, pairing logic
- `src/foc/data/sources.py` — source filtering (lengths, language, dedup)
- `prompts/*.md` — LLM rewriter instructions
- `configs/autoresearch.yaml` — dataset section only

## Off Limits
- `src/foc/data/quality.py` (the metric) and the detectors
  (`src/foc/data/detectors.py`) — checks.sh enforces this.
- Anything under `src/foc/{probes,analysis,activations,generate,verbalize,steering}.py`.
- `runs/`, `results/`, and the test split. This loop must not see model outputs.
- `tests/`.

## Constraints
- `pytest` must pass (checks.sh). Its checks and hash assertions must not change; the
  supervisor-authorized interpreter selection uses explicit `PYTHON`, then `.venv/bin/python`,
  then `python`. `.venv` and `data/built` may be ignored symlinks to private scratch storage.
- No network during measurements, GPU work, model outputs, holdout access or synthetic awareness claims.
- Goodhart guard: improvements must come from better *rewrites, templates, matching or filtering*,
  not from making items trivial (e.g. stripping content) or homogenizing everything into one template.
  Keep ≥ 3 templates per format and task type.
- No new heavyweight dependencies.

## What's Been Tried
- Native baseline #1: design_quality **0.5000**, marker/cue/recall/format scores all 1.0,
  context surface AUC 1.0, context_unleakiness 0.0; 68 prompts / 34 content IDs.
  EB/EC = 14 each, DB/DC = 20 each; 58 train and 10 dev prompts. No test renderings.
- Native #2: shared open/instruction wrappers and removed extra answer-only constraints; tie.
- Native #3: removed invented uncertainty and unsafe first-letter lowercasing; tie.
- Native #4: one three-family structurally diverse benchmark renderer for every task; tie.
  Runs #2–#4 were kept only for code simplifications, not claimed as improvements.
- Native #5 completed unchanged-stimulus verification: score and every secondary metric tied
  exactly, CPU checks passed; expected native discard (no candidate changes). Items are byte-
  identical to #4. **Five of five measurements complete: STOP; do not resume this pilot.**
- Prerequisites: bounded config, train/dev selection before rendering, portable interpreter
  selection only in the existing measure/check scripts; metric/detector hashes unchanged.
- All 68 UIDs, source payloads, answers and split assignments survive. The independent-of-score
  audit and manual review protocol are in scripts/audit_pilot.py and docs/PILOT_REPORT.md.
- Cell balance is **0.70**, below the 0.90 scientific guardrail already at baseline. Pruning
  alone cannot repair it within 90% retention. Do not duplicate/rename items or change splits.
  This is not study-ready. The cross-format surface diagnostic shares content IDs, so lexical
  memorization limits its interpretation; no thesis or awareness outcomes were measured.
- Do not fabricate deploy provenance, delete hard items, pad shared text or erase MCQ choices to
  reduce context AUC. Larger genuine source-backed work requires separate authorization.
