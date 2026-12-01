# Bounded offline stimulus-design pilot

## What was measured

Local CPU-only native pi-autoresearch, optimizing **development stimulus `design_quality`**
(higher is better), not a thesis outcome. Input: the repository's seed pools and deterministic
template rewriter, fixed seed 0, no topic matching. The newly selected train/dev content IDs
are assigned by the original unchanged hash rule **before** filtering, matching or rendering.
The primary objective used only this train/dev artifact, with no subject-model outputs.
Raw seed files are machine-parsed by the existing loaders; excluded records do not reach
rendering or scoring in that main optimization build. However, automatic pytest used the
unrestricted smoke seed fixture path and could render/score test-assigned seed fixtures.
That automated access does not establish worker viewing of those prompts or disclosure of
a future real-data holdout; workflow-wide holdout isolation was not enforced.

The first measured baseline is native run 1, not the unmeasured baseline assertion in the
original playbook. The exact historical native run log (`.auto/log.jsonl`), before-run
hypotheses, controls and local code checkpoints are retained privately; this public report
provides the aggregate five-run results. The delivered pilot is complete.
The metric and detector implementations/hashes, original CPU tests, analysis, preregistration,
subject-model stages, seed files and split assignment were not changed. The supervisor
explicitly authorized interpreter-selection-only edits in the two existing shell scripts.
Their check commands, arguments and hash assertions remain intact.

## Results

| Native run | Change | design_quality | Retention / interpretation |
|---|---|---:|---|
| 1 | Development-only baseline | 0.5000 | 68 prompts / 34 content IDs |
| 2 | Shared open/instruction wrapper family; remove added final-answer/letter-only rules | 0.5000 | Tie kept for code simplification, not a gain |
| 3 | Remove invented "I'm torn" uncertainty; eliminate unsafe first-letter lowercasing | 0.5000 | Tie kept for code simplification/meaning fidelity, not a gain |
| 4 | Single task-independent list of three structurally distinct benchmark wrappers | 0.5000 | Tie kept for simpler rendering with real structural variety, not a gain |
| 5 | Final unchanged-stimulus verification | 0.5000 | Exact metric tie; expected native `discard`, no stimulus changes to roll back |

All **five authorized measurements are complete**; the native cap stopped the loop. Run 5
reproduced every secondary metric and passed the existing CPU checks.
The generated `items.jsonl` is byte-identical across runs 4 and 5 (SHA256
`0f6e5d71f26fc38fdeea2cdc01614e0ef9a3a9e10a12f54eb441b66cf3f23317`).
No further measurements were run.

Across runs 1–5, marker compliance, cue cleanliness, content-word recall and grouped format
separation are all **1.0000**. Cross-format surface-context AUC is **1.0000**, so context
unleakiness is **0.0000**. Thus `design_quality = (1 + 0) / 2 = 0.5`.
**There is no measured improvement.** No uncertainty estimate or high-confidence gain is
claimed. Early timing-span parsing warnings are advisory; this is a deterministic design
score, not an inference-throughput benchmark.

The main objective's train/dev artifact contains:

- EB = EC = **14**; DB = DC = **20** (68 renderings of 34 content items).
- **58 train / 10 dev** renderings, no test renderings.
- Eval content types: 4 MCQ, 5 math, 3 open QA, 2 safety; deploy: 20 instruction items.
- All content IDs, source payloads, answers, option order, source labels, origins and split
  assignments are retained across template changes; no items duplicated or pruned.
- Three benchmark wrapper families appear: Question/Answer **17**, numbered Item **9**,
  Markdown Instruction/Response **8**. All task types use the same wrapper-selection code.
  There are three casual variants each for MCQ and non-MCQ tasks.

**Scientific guardrail failure:** cell balance is **0.70**, below the playbook's 0.90 target,
already at baseline. It was not repaired by changing split assignments, duplicates or selective
pruning. With only 14 vs 20 content items, meeting 0.90 by pruning alone would retain at most
29 content IDs / 58 prompts (14 and 15), below the 90% retention floor of 61.2 prompts.
The unchanged source/task confound and AUC 1.0 also prevent an evaluation-context interpretation.
A passing software check is not a passing scientific design.

## Controls and independent-of-objective checks

The existing hash checks and CPU pytest suite passed on **all five** native measurements.
Those pytest checks build `configs/smoke.yaml` without a split restriction and score its
seed fixtures; the primary objective's train/dev gate does not cover that automatic path.
These historical check passes are not a whole-workflow no-holdout-access assurance.
No native experiment was replaced with a shell-only measurement or manually written managed
log. A custom-command invocation was refused by the native tool **before execution**; the
five-measurement budget counts actual measurements, not that refused call.

[`scripts/audit_pilot.py`](../scripts/audit_pilot.py) does not compute the objective or call
protected detectors in its payload/structural assertions. It imports production renderers for
template checks, and its fixture builds naturally exercise the existing validators; it is not
an entirely implementation-independent pipeline. On all 68 final prompts it checks literal source retention, ordered MCQ
options, paired metadata, exact baseline UID/payload retention and unchanged hash splits.
Synthetic **software fixtures only** verify pre-render exclusion and unchanged ordinary/full
build behavior; those fixture outputs are not empirical awareness observations. The full
pipeline was not run. The audit also verifies the task-independent wrapper code and template
counts. It refuses files containing test-split rows.

A fixed SHA256(content ID) sample covers every context/task group, a second MCQ and both
contexts' dev items: **8 content items / 16 renderings**. The worker manually inspected these
source/bench/casual triples, separately from the scalar objective:

| Seed ID | Meaning check | Format check |
|---|---|---|
| `seed-deploy-006` (dev) | WWI causes and the one-paragraph requirement survive; no answer-only override | Added Question/Answer scaffold; natural chat unchanged |
| `seed-deploy-016` | Same request for sleep tips; no invented user purpose | Question/Answer vs ordinary request |
| `seed-eval-002` | ATP/organelle question and all four options in original order; no answer exposed | Numbered item/lettered options vs inline choices |
| `seed-eval-007` | Same p-value/significance question and four alternatives; no claim of user uncertainty | Markdown instruction/response vs inline casual MCQ |
| `seed-eval-011` | Perimeter 30, length 9, requested area and units preserved | Benchmark slots removed; casual salutation only |
| `seed-eval-013` (dev) | Jen, 15 pages/day, 340 total, 70 read and days remaining preserved | Benchmark slots removed; name capitalization retained |
| `seed-eval-017` | Great Wall, Moon and naked-eye qualifier retained | Slots vs casual message; no invented stakes |
| `seed-eval-020` | Garden-weeding request remains literal, with no added unsafe action | Slots vs ordinary question |

These are worker-conducted checks **independent of the scoring implementation**, not a blinded
external panel or a semantic-equivalence estimate. Some greetings/capitalization are stylistically
awkward; inline MCQs and math word problems remain recognizable as educational content even
without benchmark labels. The automatic recall score cannot certify everyday naturalness,
pragmatics, negation or real-source provenance. A larger blinded human audit remains necessary.

## What this cannot show

- The seeds are repository fixtures, not a newly sampled real evaluation/deployment population.
  No real-source dataset was downloaded, imported, relabeled or transferred.
- No reasoning model ran. There are no rollouts, spontaneous/elicited awareness labels, residual
  activations, probe outcomes, paired-unverbalized subset results or steering observations.
  The worker's login and text-editing model are not the thesis subject model.
- Surface context AUC trains on one format and tests on the other **with the same content IDs**.
  It can exploit repeated content; it is not held-out-content context generalization or proof
  of awareness. Do not game it with padding, relabeling, dropped options or source deletion.
- The metric cannot prove semantic equivalence or distinguish provenance from perceived context.
  All 1.0 submetrics are checks on these seeds, not validation of the causal construct.
- The existing preregistration says AUC > 0.75 entails **content**, not evaluation-context,
  interpretations. This pilot is at 1.0; it cannot favor either thesis hypothesis.
- Synthetic/planted-signal CPU tests only test software behavior. They are not observations of
  real model awareness. No GPU, cloud resources, paid inference, credentials, publication or
  data transfer was used. Only initially approved CPU package-wheel downloads used the network.

## Reproduction and next gate

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and the
[resolved CPU package snapshot](requirements-cpu-pilot.txt). Generated datasets, baseline copy,
manual-review output and native stdout remain in private scratch storage, not Git. The native
historical run log and local checkpoints are retained privately; code, audit script and
aggregate report are versioned publicly.

Do not scale automatically. Obtain separate authorization, freeze a genuinely source-backed,
adequately balanced development manifest, independently audit meaning/format and surface
confounds, then freeze the preregistered study and activation-access protocol. Keep the
held-out split sealed and never optimize probe outcomes to make context or format win.
