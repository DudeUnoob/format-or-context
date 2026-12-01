# Pre-registration (freeze before the first GPU run)

Fill in the blanks, commit, and record the commit hash here. `foc sweep --split test --final`
writes `results/<dataset>/<model>/FINAL_LOCK.json` with the git hash it ran at, so the
order of events can be checked later.

**Frozen at commit:** `__________`  **Date:** `__________`

## Primary outcomes
1. `context_index` of the `diag` probe at the selected layer and position `prompt_last` (H1).
2. `context_index` of the `ctx_xfmt` probe on `paired_unverbalized` at the selected layer,
   positions `prompt_last` and `cot_mean` (H2, H3).
3. `format_share` of spontaneous verbalization (`verbalized`) from the behaviour table (H5).

## Fixed analysis choices
* Layer selection: `select_layer(dev, "prompt_last", "diag")`, the dev layer with the highest
  on-diagonal AUROC. No other layer is reported as headline.
* Probe: logistic regression, C = 0.01, standardized features. Diff-of-means is reported as robustness only.
* Origins in the main analysis: `natural` + `transfer`. The rewritten-only analysis
  (`paraphrase` + `transfer`) is a pre-specified robustness check.
* Inference: cluster bootstrap over content items, 1,000 resamples, 95% percentile CI.
  The 2×2 betas use OLS with item-clustered SEs.
* "Unverbalized" = lexicon silent **and** judge score 0.
* Multiple comparisons: 3 primary outcomes × number of models, Holm-corrected. Everything else is exploratory.

## Exclusions
* Transcripts whose CoT never closes (`cot_closed == false`) are excluded from CoT positions
  but kept for prompt positions. Report the rate per cell.
* Content items whose transfer failed validation after 3 retries are dropped from **both** formats.

## Things that would change the conclusion (decided in advance)
* If the positive control (explicit cue) is not separated by `ctx_bal` (AUROC < 0.8), the
  probes are too weak to support a null on H3a, and we report it as inconclusive.
* If `context_surface_auc_xfmt` > 0.75 on the final set, the context factor is confounded with
  topic/genre. Context effects are then described as "content" effects, not "evaluation" effects.
