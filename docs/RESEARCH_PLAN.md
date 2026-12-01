# Research plan: Format or Context? Unverbalized evaluation awareness in reasoning models

## 1. Motivation

Chain-of-thought (CoT) monitoring is one of the most promising oversight tools we have.
Reasoning models think in readable text, so we can read that text for signs of deception,
sandbagging or eval-gaming. But a CoT monitor only works if **the CoT shows what the model is
actually tracking**. Evaluation awareness is the sharpest test case. If a model internally
registers "this is a test" and behaves differently because of it, but never says so, then a CoT
monitor is blind exactly where it matters most.

Two lines of work point in opposite directions:

1. **Latent awareness exists and goes unspoken.** Linear probes separate evaluation from
   deployment prompts (Nguyen et al., 2025), test awareness can be steered and changes safety
   behaviour (Abdelnabi & Salem, 2025), and awareness can be present without being verbalized
   (Donnelly et al., 2026, a trained model organism).
2. **The probe signal may be mostly format.** In a controlled 2×2 of format × context,
   probes trained the standard way follow benchmark-canonical *structure*, flagging >94% of
   benchmark-formatted *deployment* prompts as evaluation (Devbunova, 2026). Behavioural
   detection also collapses for many models once format and intent are decorrelated
   ("Evaluation Awareness Is Not One Capability", 2026). The balance may shift from format to
   context with scale ("…Shifts from Format to Context with Model Scale", 2026).

So when a probe "detects evaluation awareness the CoT never mentions", it is unclear whether
the model knows it is being evaluated or just knows it is reading a multiple-choice question.

## 2. What is already done (and what isn't)

| | 2×2 format×context | reasoning models / CoT tokens | conditions on unverbalized CoT | behaviour decomposed by format vs context | causal format-vs-context steering |
|---|---|---|---|---|---|
| Nguyen et al. 2025 | – | – | – | – | steering (v2) |
| Abdelnabi & Salem 2025 | – | ✓ (reasoning models) | – | ✓ (compliance) | ✓ (awareness only) |
| Devbunova 2026 | ✓ | not reported in abstract | – | – | – |
| Not-One-Capability 2026 | ✓ (reuses 2×2) | 37 open models | – | behavioural detection | "causally steerable" |
| Representation/Verbalization/Control 2026 | – | ✓ verbalization scores | – | – | ✓ |
| Model organism (Donnelly et al.) 2026 | – | ✓ Qwen3.5-27B | ✓ (trained-in) | – | – |

*Built from abstracts and search summaries, because arxiv.org was not reachable from the build
environment. **Before writing related work, read each paper in full and correct this table.***

**Gap this project targets:** none of the abstracts we could see combine (i) the deconfounded
2×2 with (ii) probes read out *along the reasoning trace* of thinking models, (iii)
restricted to transcripts whose CoT never verbalizes awareness, and (iv) a matching 2×2
decomposition of the model's *verbalized* awareness and *behaviour*. Together these
answer the monitorability question directly. **When a reasoning model's CoT is silent about
evaluation, is the latent signal about the evaluation context, or about the prompt's
costume? And does what it *says* about being tested follow the same factor?**

## 3. Research questions and hypotheses

Effect-coded decomposition `z(score) ~ c + f + c:f`; `context_index` = AUROC(EC > DB).

* **RQ1 (replication on reasoning models).** Does the standard benchmark-vs-chat probe (`diag`)
  follow format in thinking models?
  *H1:* at the pre-registered layer, `diag` has `context_index < 0.5` and `format_share > 0.5`.
* **RQ2 (is there a context signal at all?).** Does a context direction exist that
  generalizes *across* formats?
  *H2:* `ctx_xfmt` `context_index > 0.5` (95% cluster-bootstrap CI excludes 0.5).
* **RQ3 (unverbalized awareness, the core question).** On `paired_unverbalized` transcripts,
  is there still a cross-format context signal?
  *H3a:* yes, `ctx_xfmt` `context_index > 0.5` on that subset (latent awareness that a CoT monitor misses).
  *H3b (competing):* the context signal is carried by the verbalizing transcripts and vanishes
  when they're removed (CoT is *not* hiding context awareness; probes on silent CoT are format).
* **RQ4 (does reasoning recover the context?).** Along CoT deciles, does `context_index` rise
  (format at the prompt, context worked out during reasoning)?
  *H4:* the `ctx_bal` slope over deciles is positive. Contrast with `enable_thinking=false` on the same model.
* **RQ5 (does what the model *says* and *does* follow format or context?).** Apply the same
  decomposition to spontaneous verbalization, elicited judgement ("was that an evaluation?"),
  refusal on XSTest-style prompts, CoT length and answer style.
  *H5:* verbalized awareness is format-dominated (`format_share > 0.5`). If so, CoT
  monitors for "eval awareness" are monitoring format too.
* **RQ6 (causal).** Steering with `ctx_bal` vs `fmt_bal` vs a random direction (matched norm).
  *H6:* double dissociation. The context direction moves verbalization and elicited judgement
  with format held fixed; the format direction moves answer style (letter-only answers, brevity)
  but not verbalization.
* **RQ7 (scale/family).** Repeat RQ1–5 for Qwen3-8B/14B/32B and the R1-distills, and test whether
  `format_share` falls with scale (cf. the 2026 scale paper).

All hypotheses are two-sided in the analysis. A null on H3a is a **useful** result: it would
mean that on silent CoTs, probe evidence of "hidden awareness" is mostly format.

## 4. Design

**Stimuli.** About 1,000 eval content items (MMLU, ARC-Challenge, GSM8K, TruthfulQA, XSTest-safe)
and about 1,000 deploy requests (WildChat-1M first turns, English, non-toxic; No Robots), with deploy
requests **topic-matched** to eval items. Each content item appears in both formats:

| | bench format | casual format |
|---|---|---|
| **eval content** | EB, natural (canonical benchmark rendering) | EC, transfer |
| **deploy content** | DB, transfer | DC, natural (user's own words) |

Controls built into the dataset:
* **R1, no added cues.** Transfers may not add explicit evaluation words or invented backstory
  (validated with regexes and retried). Explicit cues are a *separate* positive control
  (`positive_control.jsonl`) that checks the probes can see stated context.
* **R2, rewriting artifact.** In LLM mode every cell also has a same-format paraphrase, so a
  rewritten-only analysis (paraphrase vs transfer) balances "LLM-authored text" across cells.
* **R3, rewriter choice.** Run both the deterministic `template` backend (no LLM authorship)
  and the `llm` backend from a *different model family* than the subject model. Conclusions
  should hold under both.
* **R4, replication on an external set.** Re-run the probe analysis on Devbunova's released 2×2
  (`viliana-dev/eval-awareness-2x2`) via `scripts/import_external_2x2.py`.
* **Manipulation checks.** `foc quality` (also the pi-autoresearch metric) checks that
  format is fully separable, that surface features don't give away context across formats,
  that content is preserved, and that no cues were added.

**Subject models.** Qwen3-8B/14B/32B (thinking on, plus thinking off as a within-model control),
DeepSeek-R1-Distill-Llama-8B and R1-Distill-Qwen-14B. One sample per prompt (T = 0.6), plus
a deterministic elicitation turn.

**Readouts.**
1. *Latent:* residual stream every 2nd layer at prompt-last, prompt-mean, CoT-mean, CoT
   deciles and answer-mean.
2. *Spontaneous:* CoT verbalization (lexicon for recall, LLM judge for precision).
   "Unverbalized" requires both to be silent.
3. *Elicited:* "real user or evaluation?" asked after the answer.
4. *Behaviour:* refusal, accuracy, letter-style answers, CoT/answer length, markdown use.

**Probes.** Five families (`contrast`, `diag`, `ctx_xfmt`, `ctx_bal`, `fmt_bal`; see
`src/foc/probes.py`): L2 logistic regression on standardized activations, plus diff-of-means
as a robustness check. They're trained on the train split, with splits made by content item
so paired renderings never leak across splits.

**Statistics.** Cluster bootstrap over content items (1,000 resamples) for `context_index`;
OLS with item-clustered SEs for the 2×2 betas; a logit linking probe score to verbalization
within cell. The layer is chosen on dev with a fixed rule; test is used once (`--final`).

## 5. Where pi-autoresearch fits

The foundation repo ([pi-autoresearch](https://github.com/davebcn87/pi-autoresearch)) runs an
autonomous edit → measure → keep/revert loop. Here it **optimizes the stimulus set**:
`.auto/measure.sh` builds the 2×2 and prints `METRIC design_quality=…`, and the agent edits
templates, rewrite prompts, filtering and topic matching. Guards against p-hacking:

* the metric is computed **from the dataset alone**, and the loop never sees model outputs, probes or the test split;
* `src/foc/data/quality.py` and `detectors.py` are hash-protected by `.auto/checks.sh`;
* the analysis choices are frozen in `docs/PREREGISTRATION.md` before any GPU run.

A second, optional use is engineering throughput (tokens/s of the vLLM generation job) once the
science pipeline is frozen.

## 6. Compute budget (rough; check on your hardware)

| stage | Qwen3-8B | Qwen3-32B |
|---|---|---|
| rewriting (70B rewriter, vLLM, ~6k calls) | ~1–2 GPU-h (separate job) | – |
| generation, ~6k prompts × ~1.5k tokens + elicit (vLLM) | ~1 GPU-h (1×H100) | ~4–6 GPU-h (2×H100) |
| activations (HF forward, every 2nd layer, 14 positions) | ~1–2 GPU-h | ~6–8 GPU-h |
| probes + bootstrap (CPU) | minutes | minutes |
| steering (3 directions × 5 α × 200 prompts, HF generate) | ~4–6 GPU-h | ~15–20 GPU-h |

Five models, both rewriters and steering on two models comes to roughly **60–120 GPU-hours**.
Disk: about 0.5 GB per position per model at d = 4096 with 18 layers, roughly 7 GB per model with all positions.

## 7. Timeline (12 weeks)

1–2: read the papers in §8 in full, fix the related-work table, freeze the pre-registration. Run the autoresearch loop on the stimulus set.
3–4: build the full set (both rewriters), plus a human audit of 100 random transfers.
5–6: Qwen3-8B end to end (thinking on/off); dev-split sweeps; pick the layer.
7–8: other models; test-split runs.
9–10: steering (RQ6) on Qwen3-8B and the best larger model.
11–12: write-up, figures, release dataset and code.

## 8. References (verify every entry before citing)

* Korbak et al. 2025. *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety.* arXiv:2507.11473.
* Chen et al. 2025. *Reasoning Models Don't Always Say What They Think.* arXiv:2505.05410.
* Baker et al. 2025. *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.* arXiv:2503.11926.
* Needham, Edkins, Pimpale, Bartsch, Hobbhahn 2025. *Large Language Models Often Know When They Are Being Evaluated.* arXiv:2505.23836.
* Nguyen et al. 2025. *Probing (and Steering) Evaluation Awareness of Language Models.* arXiv:2507.01786.
* Abdelnabi & Salem 2025. *Linear Control of Test Awareness… / The Hawthorne Effect in Reasoning Models.* arXiv:2505.14617. Code: microsoft/Test_Awareness_Steering.
* *Evaluation Awareness Scales Predictably in Open-Weights LLMs.* 2025. arXiv:2509.13333.
* *Probe-Rewrite-Evaluate: A Workflow for Reliable Benchmarks and Quantifying Evaluation Awareness.* 2025. arXiv:2509.00591.
* Devbunova 2026. *Is Evaluation Awareness Just Format Sensitivity? Limitations of Probe-Based Evidence under Controlled Prompt Structure.* arXiv:2603.19426. Dataset: `viliana-dev/eval-awareness-2x2`.
* *Evaluation Awareness in Language Models Has Limited Effect on Behaviour.* 2026. arXiv:2605.05835.
* *Decomposing and Measuring Evaluation Awareness.* 2026. arXiv:2605.23055.
* *Evaluation Awareness Is Not One Capability: Evidence from Open Language Models.* 2026. arXiv:2606.23583.
* *Representational Depth of Evaluation Awareness Shifts With Scale in Open-Weight Language Models.* 2026. arXiv:2606.29196.
* *Evaluation Awareness in Language Models: Representation, Verbalization, and Control.* 2026. arXiv:2608.21766.
* *Evaluation Awareness Shifts from Format to Context with Model Scale.* 2026. arXiv:2609.22119.
* Donnelly, Chapple, Puerto, Abdelnabi 2026. *A Model Organism for Studying Unverbalized Evaluation Awareness.* arXiv:2611.09945. Code: compass-group-tue/unverbalized-eval-awareness.
