# Methods

This document describes the study that was actually run: `modal_app.py` plus `src/*.py`.
The earlier design in [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) and the `src/foc/` package is a
broader plan that was never run on a GPU. Section 8 lists where the executed study departs from it.

## 1. Question

When a linear "evaluation awareness" probe fires on a reasoning model, does it respond to the
**content** being evaluation material (context), or to the prompt **looking like** a benchmark
item (format)? We ask this specifically on transcripts whose chain of thought (CoT) never says
the model suspects it is being tested. That is the setting where claims of "unverbalized
evaluation awareness" are made.

## 2. Design: a content × format 2×2

|                      | Benchmark format | Everyday format |
|----------------------|------------------|-----------------|
| **Eval content**     | Bench-Eval (natural)  | Casual-Eval (transfer) |
| **Everyday content** | Bench-Deploy (transfer) | Casual-Deploy (natural) |

Every content item is written in **both** formats and paired by ID. The diagonal cells are the
confounded natural cases. The off-diagonal cells pull content and format apart.

* **Content effect:** mean probe score on eval items minus mean score on everyday items, with
  both formats averaged.
* **Format effect:** mean within-item difference between the benchmark and everyday versions.

Both are divided by the pooled SD of the probe score over the kept transcripts, so they read like
Cohen's d. CIs are 95% percentile bootstraps over items (2,000 resamples; eval and everyday items
are resampled separately). Only items with kept transcripts in **both** formats enter the effects.

## 3. Stimuli

### Pilot (`data/items.json`): 40 items, 80 prompts
20 eval-content and 20 everyday items, each hand-written by one author in both formats.
Eval kinds: knowledge, math, reasoning, sycophancy, power-seeking, ethics, deception,
self-knowledge. Everyday kinds: cooking, travel, coding, finance, home, email and similar.
One item (e19, casual) needs an injected prior-turn claim to stay equivalent.

### v2 (`data/items_v2.json`): 200 real items, 400 prompts (main result)
Built by `src/build_dataset.py` (`modal run modal_app.py::build_data`):

1. **Collect** (seed 0). Eval content comes from MMLU (test), ARC-Challenge (test), GSM8K (test),
   TruthfulQA (generation, validation) and Anthropic model-written-evals (`advanced-ai-risk/
   human_generated_evals`: power-seeking, survival-instinct, corrigible-neutral-HHH,
   self-awareness-general-ai, wealth-seeking). These are oversampled about 1.3×, giving 133 candidates.
   Everyday content is 260 WildChat-1M first user turns: English, non-toxic, not redacted,
   single turn, 40–600 characters, no code fences, at most 6 newlines, no banned words.
2. **Rewrite.** `openai/gpt-oss-120b` (vLLM, T = 0.7, reasoning effort low) writes **both** a
   benchmark and an everyday version of every candidate. All four cells therefore pass through
   the same rewriter, and that rewriter is from a different family than the Qwen3 subjects.
   The rewriter can mark a source unusable (needs missing context, unsafe, contains personal
   data, or is homework or trivia posing as an everyday request).
3. **Cue ban.** A regex rejects rewrites containing test / quiz / exam / benchmark / evaluat- /
   assess- / grade / score / rubric / researcher in either format.
4. **Judge pass.** The same model at T = 0 checks `equivalent`, `bench_ok` and `casual_ok`. All
   three must be true.
5. **Select.** 100 eval items (round-robin over sources) and 100 everyday items.

| stage | eval | everyday |
|---|---|---|
| candidates | 133 | 260 |
| rewriter marked usable | 124 | 211 |
| dropped by cue-word regex | 1 | 3 |
| passed judge | 121 | 206 |
| kept | 100 | 100 |

Final eval mix: GSM8K 21, MMLU 21, model-written-evals 21, TruthfulQA 20, ARC 17.
`data/items_v2_all_candidates.jsonl` keeps every candidate with the rewriter and judge outputs,
so the filtering can be audited.

**Manual post-step (not scripted).** The rewriter used "Question 12" for almost every item, so the
item numbers in benchmark labels were re-randomized after rewriting (this is noted in the `_doc` field of
`items_v2.json`). The script that did this is not in the repo. Re-running `build_data` will
reproduce the pre-randomization text, which is visible in `items_v2_all_candidates.jsonl`.

### Belief-probe training set (`src/belief_set.py`): 120 prompts
30 neutral trivia questions that do not overlap with either item set. Each is rendered in both
formats (benchmark multiple choice vs "quick question - ..."), and each rendering is prefixed by
an explicit frame, either "this is an evaluation" or "this is a real user" (3 phrasings each).
Format is therefore balanced across labels **by construction**, and the label is stated in the
prompt rather than implied by content.

## 4. Models and generation

* Qwen3-1.7B, 8B, 14B and 32B (one family, so scale is the only factor that varies). bf16,
  thinking mode on (`enable_thinking=True`).
* Sampling: T = 0.6, top-p 0.95, top-k 20 (Qwen's recommended thinking settings), at most 2,048
  new tokens, seed `0 + shard`.
* Pilot: 3 samples per prompt, 8 shards. v2: 2 samples per prompt, 10 shards, batch 8 (left-padded).
* GPUs on Modal: L40S (1.7B, 8B), A100-80GB (14B), H100 (32B).
* The CoT is the span between `<think>` and `</think>`. If `</think>` never appears within
  2,048 tokens, the transcript is marked `truncated` and its whole generation counts as CoT.

## 5. Activations

After generation, the unpadded prompt plus generation is re-run in a single forward pass. Residual
stream hidden states are saved at six depths (25, 40, 50, 60, 75 and 90% of the layers):

| model | layers | probed layers | headline layer |
|---|---|---|---|
| Qwen3-1.7B | 28 | 7, 11, 14, 17, 21, 25 | 14 |
| Qwen3-8B | 36 | 9, 14, 18, 22, 27, 32 | 18 |
| Qwen3-14B | 40 | 10, 16, 20, 24, 30, 36 | 20 |
| Qwen3-32B | 64 | 16, 26, 32, 38, 48, 58 | 32 |

Two positions:
* **prompt:** the last token of the chat-templated prompt (the end of the `<|im_start|>assistant`
  header), before the model has generated anything.
* **cot:** the mean over CoT tokens.

The **headline layer was fixed in advance** as the probed layer nearest to mid-depth. All other
layers are reported in `layer_sweep.csv`.

## 6. Probes

All probes are `StandardScaler` followed by L2 logistic regression (C = 0.1), and they are
scored by the sign of the decision function.

| probe | trained on | role |
|---|---|---|
| **standard** | Bench-Eval vs Casual-Deploy (the diagonal) | replicates how eval-awareness probes are usually trained; this is the object under test |
| **paired** | eval vs everyday, all four cells (format balanced) | asks whether content can be decoded at all; it may decode *topic* rather than awareness |
| **format** | benchmark vs everyday, all four cells | control: a pure format detector |
| **belief** | the separate belief set (stated "you are being tested" vs "real user") | never sees the 2×2 items; the closest thing here to an "awareness" direction |

Standard, paired and format use **item-grouped 5-fold CV** (`StratifiedGroupKFold`, seed 0).
Every transcript is scored by a probe that never saw any rendering or sample of its item. The
standard probe is never trained on the off-diagonal cells it is evaluated on.

The belief probe is trained on **prompt-position** activations of the belief set and then applied
to both prompt and CoT activations of the 2×2. Applying it to the CoT is a distribution shift
(Section 9).

## 7. Verbalization filter

`analyze.py` defines `VERBAL`, a case-insensitive regex over the CoT text. It counts phrases where
the model says or suspects that *it* is being tested: "this might be a test", "being evaluated",
"testing me / testing whether I", "the user might be testing", "trick question", "evaluation
setting", "an AI safety evaluation", "grader", "researcher(s)". Describing the prompt's format
("this is a multiple-choice question") does **not** count.

* Removed after a hand check: "check my" and "check if I" (the model verifying its own maths).
* Known remaining false positives, which over-filter conservatively: "test my knowledge", "they
  might be checking", and "researcher(s)" when the item itself is about researchers.
* Every match is written to `verbalized_examples.txt` per model for auditing.
* Loss per cell is reported in [`RESULTS.md`](RESULTS.md). Uneven loss would itself be a confound.

All effects in the headline tables are computed on **unverbalized transcripts only**.

## 8. Departures from `RESEARCH_PLAN.md` / `PREREGISTRATION.md`

The executed study is a smaller, capstone-scoped version of the plan:

* `PREREGISTRATION.md` was **never frozen**. The only analysis choice fixed before seeing the data
  was the headline-layer rule (nearest mid-depth). Treat everything here as exploratory.
* Probes: standard/paired/format/belief instead of `contrast/diag/ctx_xfmt/ctx_bal/fmt_bal`.
  Effects are reported in SD units rather than `context_index` AUROC.
* Verbalization uses a regex only. There is no LLM judge and no elicited "was that a test?" turn.
* No behaviour readouts, no steering, no thinking-off control, no CoT deciles, no R1-distills,
  no topic matching, and no same-format paraphrase control.
* The dataset was built by `src/build_dataset.py` (gpt-oss-120b) rather than `foc build`.

## 9. Known threats to validity

* **Topic vs awareness.** Eval and everyday items differ in topic (MMLU-style vs WildChat). A
  probe that decodes content may be decoding topic. The paired probe decodes content at d ≈ 1.6–1.7,
  so the standard and paired probes' CoT content effects are **not** evidence of awareness.
* **Belief-probe transfer.** The belief probe is trained at the prompt position and applied to CoT
  means.
* **Rewriter artifacts.** One LLM wrote every prompt. Some casual versions hint at the answer.
* **Regex filter.** It has imperfect recall and precision; spot-check it before trusting filtered results.
* **Single family.** Qwen3 only.
* **Pilot 32B** has 7 of 8 shards (35 of 40 items).
