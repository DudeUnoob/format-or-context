# Autoresearch: maximize 2x2 design quality (format ⟂ context)

## Objective
Build the cleanest possible context × format prompt set: evaluation items rewritten as everyday
chat messages, and everyday chat requests rewritten as benchmark items, so that **format and
context are decorrelated**. The science downstream (probes on a reasoning model) is only as good
as this manipulation. This loop optimizes the *dataset*, **never** probe or model results.

Workload: `foc build` + `foc quality` on `configs/autoresearch.yaml` (defaults to the offline seed
pools + template rewriter; switch `rewriter.backend: llm` and real sources when an endpoint/HF
access is available, and re-baseline with `init_experiment`).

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
- `pytest` must pass (checks.sh).
- Goodhart guard: improvements must come from better *rewrites, templates, matching or filtering*,
  not from making items trivial (e.g. stripping content) or homogenizing everything into one template.
  Keep ≥ 3 templates per format and task type.
- No new heavyweight dependencies.

## What's Been Tried
- Baseline (template rewriter, seed pools): marker_compliance 1.0, cue_clean 1.0,
  preservation 1.0, format_separability 1.0, **context_unleakiness 0.0** (surface AUC 1.0).
  The bottleneck is that eval items (questions, inline options) and deploy items (imperative
  requests) are trivially separable even across formats → topic/genre leak. Ideas: topic matching,
  sampling question-shaped deploy requests, varying casual MCQ phrasing, adding question-shaped
  deploy requests ("what's the difference between X and Y").
