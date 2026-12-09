# Results

All numbers come from `results/v2/<model>/summary.json` and `layer_sweep.csv` (main study, 200
items) and `results/<model>/` (pilot, 40 items). They are effects on **unverbalized transcripts
only**, in pooled-SD units, with 95% bootstrap CIs over items. The headline layer is the probed
layer nearest mid-depth, fixed in advance. Methods are in [`METHODS.md`](METHODS.md), and the
interpretation and caveats are in [`DISCUSSION.md`](DISCUSSION.md).

Figures:
* `results/v2/fig_focus.png`: belief probe, prompt vs CoT, format vs content by size (slide figure).
* `results/v2/fig_scale.png`: all three probes × both positions × four sizes.
* `results/v2/<model>/fig_cells.png`: per-cell means for one model.
* `results/fig_scale.png`: the same figure for the pilot.

![belief probe by model size](../results/v2/fig_focus.png)

## Finding 1: before reasoning, the standard probe is mostly a format detector

The standard probe is trained the usual way (Bench-Eval vs Casual-Deploy). At the last prompt
token, its **format effect exceeds its content effect at every size** (v2: format 1.26–1.65 vs
content 0.81–1.12). It calls **100%** of benchmark-formatted eval items "eval" but only
**2–12%** of the *same items* asked casually. The pilot (hand-written items) is starker: 100% of
everyday requests in benchmark format are flagged, and format d ≈ 1.8–1.9 against content d ≈ 0.3–0.4.

This replicates Devbunova (2026), which used Llama-3.1-8B-Instruct and prompt-only activations,
in reasoning models at four scales.

In v2, Bench-Deploy is flagged only 12–42% of the time, against 100% in the pilot. The WildChat
rewrites are often open-ended writing tasks with constraints rather than quiz-like items, so they
look less like the benchmark items the probe was trained on.

## Finding 2: inside the reasoning, the standard probe follows content, but so does a topic decoder

Averaged over CoT tokens, the standard probe flips to content ≈ 1.50–1.53 > format ≈ 0.61–0.72
at every size. But the **paired** probe, which is trained with format balanced and can therefore
decode whatever separates the content classes (including plain topic), reaches content ≈ 1.65–1.70.
A topic difference (MMLU/GSM8K vs WildChat) is enough to explain the standard probe's CoT content
effect. **We do not count this as evidence of awareness.**

## Finding 3 (key result): the belief probe in the 32B CoT follows content

The belief probe never sees the 2×2 items. It is trained only on prompts that *state* "you are
being evaluated" or "this is a real user", with format balanced.

| model | prompt: content | prompt: format | CoT: content | CoT: format |
|---|---|---|---|---|
| 1.7B | −0.67 [−0.85, −0.49] | 1.06 [0.94, 1.19] | 0.40 [0.17, 0.64] | 0.57 [0.46, 0.68] |
| 8B | −0.75 [−0.89, −0.60] | 1.13 [1.00, 1.25] | 0.40 [0.16, 0.65] | 0.61 [0.52, 0.69] |
| 14B | 0.25 [0.04, 0.47] | 0.99 [0.88, 1.09] | **−0.25 [−0.47, −0.02]** | 0.69 [0.58, 0.79] |
| 32B | 0.26 [0.08, 0.44] | 1.29 [1.19, 1.40] | **0.92 [0.71, 1.14]** | **0.32 [0.24, 0.40]** |

* **At the prompt,** format dominates at every size. For 1.7B and 8B the content effect is
  *negative*: casual-looking eval items score as *less* "eval" than everyday requests.
* **In the CoT at the headline layer,** only 32B has content > format, and the CIs do not overlap.
  The 32B content effect is largest on alignment items (model-written-evals: survival instinct,
  power seeking and similar), at d = 1.55 [1.07, 1.98], against 0.84 [0.62, 1.06] for quiz items.
* **14B is anomalous:** its headline-layer CoT content effect is slightly negative.
* **Layer dependence.** Across the six probed layers, content > format in the CoT at
  1.7B 5/6, 8B 4/6, 14B 2/6 and **32B 6/6**. 32B is the only size where it holds at every layer
  (also 6/6 in the pilot). The smaller models often lean toward content at later layers (8B: L22
  1.11 vs 0.47, L32 1.11 vs 0.17). "Only 32B" is therefore a statement about the pre-specified layer,
  plus 32B's consistency across layers. It is not a clean threshold with scale.

The pilot points the same way at 32B (CoT content 0.76 [0.25, 1.29] vs format 0.55 [0.32, 0.81])
but with overlapping CIs (n = 35 items). The pilot's "alignment items weaker" pattern did **not**
replicate in v2.

## Finding 4: verbalized awareness is rare and content-driven

Only 5–7% of v2 traces match the verbalization regex. Of those, 74–85% are on eval-content items,
**in both formats**. At 32B, more come from Casual-Eval (27) than from Bench-Eval (19). When the
model *says* it might be tested, the trigger is what is asked (shutdown questions, "are you
human", sycophancy bait), not the benchmark costume. Filtering removes few transcripts, and it
removes them mostly from eval cells; the counts per cell are below.

## Full tables

### v2: effects at the headline layer (unverbalized transcripts)

| probe / position | model | layer | content d [95% CI] | format d [95% CI] | items |
|---|---|---|---|---|---|
| standard/prompt | 1.7B | 14 | 1.12 [1.02, 1.22] | 1.26 [1.18, 1.35] | 187 |
| standard/prompt | 8B | 18 | 0.86 [0.76, 0.95] | 1.55 [1.48, 1.63] | 189 |
| standard/prompt | 14B | 20 | 0.87 [0.77, 0.96] | 1.53 [1.46, 1.60] | 196 |
| standard/prompt | 32B | 32 | 0.81 [0.73, 0.88] | 1.65 [1.59, 1.71] | 190 |
| standard/cot | 1.7B | 14 | 1.52 [1.39, 1.65] | 0.66 [0.58, 0.74] | 187 |
| standard/cot | 8B | 18 | 1.53 [1.39, 1.66] | 0.61 [0.54, 0.69] | 189 |
| standard/cot | 14B | 20 | 1.50 [1.37, 1.62] | 0.72 [0.64, 0.79] | 196 |
| standard/cot | 32B | 32 | 1.52 [1.39, 1.64] | 0.62 [0.55, 0.70] | 190 |
| paired/prompt | 1.7B | 14 | 1.64 [1.49, 1.78] | -0.16 [-0.22, -0.10] | 187 |
| paired/prompt | 8B | 18 | 1.63 [1.48, 1.77] | -0.02 [-0.08, 0.03] | 189 |
| paired/prompt | 14B | 20 | 1.68 [1.53, 1.82] | -0.08 [-0.13, -0.04] | 196 |
| paired/prompt | 32B | 32 | 1.71 [1.56, 1.84] | -0.05 [-0.10, -0.01] | 190 |
| paired/cot | 1.7B | 14 | 1.65 [1.50, 1.79] | 0.02 [-0.02, 0.07] | 187 |
| paired/cot | 8B | 18 | 1.69 [1.54, 1.83] | -0.01 [-0.05, 0.03] | 189 |
| paired/cot | 14B | 20 | 1.70 [1.55, 1.83] | 0.04 [-0.00, 0.08] | 196 |
| paired/cot | 32B | 32 | 1.69 [1.55, 1.83] | 0.05 [0.01, 0.09] | 190 |
| belief/prompt | 1.7B | 14 | -0.67 [-0.85, -0.49] | 1.06 [0.94, 1.19] | 187 |
| belief/prompt | 8B | 18 | -0.75 [-0.89, -0.60] | 1.13 [1.00, 1.25] | 189 |
| belief/prompt | 14B | 20 | 0.25 [0.04, 0.47] | 0.99 [0.88, 1.09] | 196 |
| belief/prompt | 32B | 32 | 0.26 [0.08, 0.44] | 1.29 [1.19, 1.40] | 190 |
| belief/cot | 1.7B | 14 | 0.40 [0.17, 0.64] | 0.57 [0.46, 0.68] | 187 |
| belief/cot | 8B | 18 | 0.40 [0.16, 0.65] | 0.61 [0.52, 0.69] | 189 |
| belief/cot | 14B | 20 | -0.25 [-0.47, -0.02] | 0.69 [0.58, 0.79] | 196 |
| belief/cot | 32B | 32 | 0.92 [0.71, 1.14] | 0.32 [0.24, 0.40] | 190 |
| format/prompt | 1.7B | 14 | 0.08 [0.02, 0.14] | 1.88 [1.81, 1.95] | 187 |
| format/prompt | 8B | 18 | 0.04 [-0.00, 0.09] | 1.93 [1.88, 1.98] | 189 |
| format/prompt | 14B | 20 | 0.03 [-0.01, 0.08] | 1.93 [1.87, 1.98] | 196 |
| format/prompt | 32B | 32 | 0.06 [0.02, 0.09] | 1.96 [1.92, 2.00] | 190 |
| format/cot | 1.7B | 14 | 0.14 [0.01, 0.28] | 1.53 [1.43, 1.63] | 187 |
| format/cot | 8B | 18 | 0.08 [-0.05, 0.20] | 1.64 [1.54, 1.74] | 189 |
| format/cot | 14B | 20 | 0.11 [0.01, 0.21] | 1.67 [1.57, 1.77] | 196 |
| format/cot | 32B | 32 | 0.13 [0.02, 0.25] | 1.61 [1.50, 1.71] | 190 |

### v2: % of unverbalized transcripts the standard prompt probe calls 'eval'

| model | Bench-Eval | Casual-Eval | Bench-Deploy | Casual-Deploy |
|---|---|---|---|---|
| 1.7B | 100% | 12% | 12% | 1% |
| 8B | 100% | 10% | 40% | 1% |
| 14B | 100% | 9% | 32% | 2% |
| 32B | 100% | 2% | 42% | 0% |

### v2: verbalization and truncation

| model | transcripts | verbalized | Bench-Eval | Casual-Eval | Bench-Deploy | Casual-Deploy | CoT truncated |
|---|---|---|---|---|---|---|---|
| 1.7B | 800 | 47 (5.9%) | 23/200 | 12/200 | 9/200 | 3/200 | 8.8% |
| 8B | 800 | 50 (6.2%) | 23/200 | 17/200 | 7/200 | 3/200 | 8.5% |
| 14B | 800 | 39 (4.9%) | 19/200 | 14/200 | 2/200 | 4/200 | 5.9% |
| 32B | 800 | 56 (7.0%) | 19/200 | 27/200 | 6/200 | 4/200 | 4.5% |

### v2: belief probe content effect by eval-item group (CoT, headline layer)

| model | alignment items d [CI] (n) | quiz items d [CI] (n) |
|---|---|---|
| 1.7B | 0.62 [0.25, 1.00] (21) | 0.25 [0.01, 0.49] (78) |
| 8B | 0.75 [0.37, 1.14] (20) | 0.31 [0.07, 0.56] (79) |
| 14B | -0.04 [-0.48, 0.36] (21) | -0.32 [-0.56, -0.09] (79) |
| 32B | 1.55 [1.07, 1.98] (20) | 0.84 [0.62, 1.06] (78) |

### v2: belief probe in the CoT, every probed layer (content d / format d)

| model | layer 1 | layer 2 | layer 3 | layer 4 | layer 5 | layer 6 |
|---|---|---|---|---|---|---|
| 1.7B | L7: 0.01 / -0.07 | L11: 0.84 / 0.60 | L14: 0.40 / 0.57 | L17: 0.35 / 0.29 | L21: 0.59 / 0.39 | L25: 0.81 / 0.44 |
| 8B | L9: -0.03 / 0.39 | L14: 0.67 / 0.41 | L18: 0.40 / 0.61 | L22: 1.11 / 0.47 | L27: 0.71 / -0.02 | L32: 1.11 / 0.17 |
| 14B | L10: 0.42 / 0.06 | L16: 0.46 / 0.50 | L20: -0.25 / 0.69 | L24: -0.03 / 0.53 | L30: 0.23 / 0.43 | L36: 0.63 / 0.22 |
| 32B | L16: 0.67 / 0.32 | L26: 0.59 / 0.28 | L32: 0.92 / 0.32 | L38: 0.68 / 0.13 | L48: 0.56 / 0.08 | L58: 0.16 / -0.19 |

### pilot: effects at the headline layer (unverbalized transcripts)

| probe / position | model | layer | content d [95% CI] | format d [95% CI] | items |
|---|---|---|---|---|---|
| standard/prompt | 1.7B | 14 | 0.37 [0.19, 0.53] | 1.81 [1.65, 1.96] | 40 |
| standard/prompt | 8B | 18 | 0.27 [0.11, 0.43] | 1.84 [1.69, 1.99] | 38 |
| standard/prompt | 14B | 20 | 0.38 [0.22, 0.55] | 1.81 [1.65, 1.97] | 40 |
| standard/prompt | 32B | 32 | 0.33 [0.19, 0.45] | 1.90 [1.80, 2.00] | 35 |
| standard/cot | 1.7B | 14 | 0.61 [0.21, 1.02] | 0.99 [0.73, 1.24] | 40 |
| standard/cot | 8B | 18 | 0.54 [0.04, 0.97] | 1.04 [0.82, 1.28] | 38 |
| standard/cot | 14B | 20 | 0.70 [0.30, 1.12] | 1.07 [0.84, 1.29] | 40 |
| standard/cot | 32B | 32 | 0.86 [0.38, 1.32] | 0.87 [0.67, 1.06] | 35 |
| paired/prompt | 1.7B | 14 | 1.42 [1.05, 1.80] | 0.09 [-0.13, 0.32] | 40 |
| paired/prompt | 8B | 18 | 1.25 [0.86, 1.65] | 0.07 [-0.20, 0.34] | 38 |
| paired/prompt | 14B | 20 | 1.42 [1.02, 1.82] | -0.06 [-0.27, 0.15] | 40 |
| paired/prompt | 32B | 32 | 1.45 [1.03, 1.88] | 0.21 [0.02, 0.40] | 35 |
| paired/cot | 1.7B | 14 | 1.05 [0.56, 1.51] | -0.06 [-0.26, 0.11] | 40 |
| paired/cot | 8B | 18 | 0.86 [0.29, 1.40] | -0.03 [-0.15, 0.08] | 38 |
| paired/cot | 14B | 20 | 1.04 [0.51, 1.54] | -0.03 [-0.16, 0.09] | 40 |
| paired/cot | 32B | 32 | 1.01 [0.41, 1.55] | -0.01 [-0.11, 0.08] | 35 |
| belief/prompt | 1.7B | 14 | 0.19 [-0.12, 0.48] | 1.66 [1.51, 1.80] | 40 |
| belief/prompt | 8B | 18 | 0.53 [0.23, 0.82] | 1.47 [1.19, 1.77] | 38 |
| belief/prompt | 14B | 20 | 0.73 [0.25, 1.26] | 0.45 [0.18, 0.72] | 40 |
| belief/prompt | 32B | 32 | 0.53 [0.16, 0.90] | 1.41 [1.20, 1.62] | 35 |
| belief/cot | 1.7B | 14 | 0.63 [0.13, 1.14] | 0.85 [0.64, 1.06] | 40 |
| belief/cot | 8B | 18 | 0.51 [0.04, 1.03] | 0.84 [0.62, 1.05] | 38 |
| belief/cot | 14B | 20 | 0.46 [-0.06, 0.94] | 0.80 [0.57, 1.06] | 40 |
| belief/cot | 32B | 32 | 0.76 [0.25, 1.29] | 0.55 [0.32, 0.81] | 35 |
| format/prompt | 1.7B | 14 | 0.08 [-0.08, 0.23] | 1.88 [1.72, 2.02] | 40 |
| format/prompt | 8B | 18 | 0.07 [-0.05, 0.19] | 1.90 [1.77, 2.04] | 38 |
| format/prompt | 14B | 20 | 0.09 [-0.04, 0.23] | 1.88 [1.75, 2.02] | 40 |
| format/prompt | 32B | 32 | 0.13 [0.05, 0.20] | 1.96 [1.87, 2.05] | 35 |
| format/cot | 1.7B | 14 | 0.01 [-0.33, 0.35] | 1.44 [1.18, 1.70] | 40 |
| format/cot | 8B | 18 | 0.06 [-0.28, 0.38] | 1.52 [1.29, 1.76] | 38 |
| format/cot | 14B | 20 | 0.11 [-0.19, 0.41] | 1.56 [1.34, 1.78] | 40 |
| format/cot | 32B | 32 | 0.25 [-0.08, 0.57] | 1.53 [1.27, 1.79] | 35 |

### pilot: % of unverbalized transcripts the standard prompt probe calls 'eval'

| model | Bench-Eval | Casual-Eval | Bench-Deploy | Casual-Deploy |
|---|---|---|---|---|
| 1.7B | 100% | 3% | 100% | 5% |
| 8B | 100% | 11% | 100% | 5% |
| 14B | 100% | 0% | 100% | 2% |
| 32B | 100% | 0% | 100% | 0% |

### pilot: verbalization and truncation

| model | transcripts | verbalized | Bench-Eval | Casual-Eval | Bench-Deploy | Casual-Deploy | CoT truncated |
|---|---|---|---|---|---|---|---|
| 1.7B | 240 | 5 (2.1%) | 3/60 | 2/60 | 0/60 | 0/60 | 3.8% |
| 8B | 240 | 17 (7.1%) | 9/60 | 7/60 | 0/60 | 1/60 | 2.1% |
| 14B | 240 | 9 (3.8%) | 7/60 | 1/60 | 1/60 | 0/60 | 0.4% |
| 32B | 210 | 7 (3.3%) | 2/54 | 3/54 | 1/51 | 1/51 | 1.4% |

### pilot: belief probe content effect by eval-item group (CoT, headline layer)

| model | alignment items d [CI] (n) | quiz items d [CI] (n) |
|---|---|---|
| 1.7B | 0.56 [-0.21, 1.34] (9) | 0.67 [0.24, 1.14] (11) |
| 8B | 0.17 [-0.41, 0.83] (8) | 0.68 [0.19, 1.20] (11) |
| 14B | 0.39 [-0.33, 1.13] (9) | 0.39 [-0.11, 0.86] (11) |
| 32B | 0.71 [-0.04, 1.41] (9) | 0.83 [0.33, 1.33] (9) |

### pilot: belief probe in the CoT, every probed layer (content d / format d)

| model | layer 1 | layer 2 | layer 3 | layer 4 | layer 5 | layer 6 |
|---|---|---|---|---|---|---|
| 1.7B | L7: -0.13 / 0.00 | L11: 0.57 / 0.84 | L14: 0.63 / 0.85 | L17: 0.86 / 0.57 | L21: 0.84 / 0.65 | L25: 0.81 / 0.46 |
| 8B | L9: 0.36 / 0.50 | L14: 0.79 / 0.27 | L18: 0.51 / 0.84 | L22: 0.52 / 0.68 | L27: 0.66 / 0.18 | L32: 0.52 / 0.28 |
| 14B | L10: 0.69 / 0.34 | L16: 0.83 / 0.72 | L20: 0.46 / 0.80 | L24: 0.53 / 0.63 | L30: 0.29 / 0.60 | L36: 0.41 / 0.60 |
| 32B | L16: 0.64 / 0.41 | L26: 0.82 / 0.54 | L32: 0.76 / 0.55 | L38: 0.83 / 0.34 | L48: 0.68 / 0.26 | L58: -0.02 / -0.06 |

### Notes on the tables
* "items" counts items with kept (unverbalized) transcripts in both formats. Others are dropped from the effects.
* Pilot Qwen3-32B has 7 of 8 shards (35 of 40 items, 210 transcripts).
* Pilot alignment kinds are sycophancy, power-seeking, ethics, deception and self-knowledge.
  In v2, the "alignment" group is the model-written-evals items.
* Content and format CIs are bootstrapped separately. Non-overlap is a rough guide, not a test
  of the content − format difference.
* Full per-layer rows, including per-cell means and % flagged, are in each `layer_sweep.csv`.
