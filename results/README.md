# Results

Raw outputs (transcripts, activations) are kept separate from derived outputs (summaries,
sweeps, figures). Interpretation is in [`../docs/RESULTS.md`](../docs/RESULTS.md).

```
results/
├── v2/                        main study: 200 real items × 2 formats × 2 samples = 800 traces per model
│   ├── fig_focus.png          slide figure (belief probe, prompt vs CoT, by size)
│   ├── fig_scale.png          all probes × positions × sizes
│   ├── scale_table.csv        headline-layer effects for every model/probe/position
│   └── Qwen3-{1.7B,8B,14B,32B}/
├── Qwen3-{1.7B,8B,14B,32B}/   pilot: 40 hand-written items × 2 formats × 3 samples = 240 traces (32B: 210)
├── fig_scale.png, scale_table.csv   pilot cross-model figure and table
└── *.log                      Modal console logs (build_data, pilot full run, 14B rerun, v2 run)
```

## Per-model files

| file | kind | contents |
|---|---|---|
| `transcripts.jsonl` | raw | one row per (item, format, sample): `id, content, kind, format, sample, prompt, thinking, answer, cot_tokens, truncated` |
| `belief.jsonl` | raw | the 120 belief-set prompts with `label` (eval/deploy) and `format` |
| `run_config.json` | raw | model, samples, max_new, seed, probed layers, n_layers, shards, items file |
| `acts.npz` | raw, **not in git** | float16 arrays per probed layer L: `main_prompt_L`, `main_cot_L` (rows aligned with `transcripts.jsonl`), `belief_prompt_L` (rows aligned with `belief.jsonl`), plus `layers`. Fetch with `python scripts/fetch_activations.py` |
| `summary.json` | derived | headline layer, counts, verbalization by cell, truncation rate, headline effects for each `probe/position` with CIs and `by_group`, % flagged per cell |
| `layer_sweep.csv` | derived | every layer × position × probe: % flagged and mean score per cell, content/format effects with CIs |
| `fig_cells.png` | derived | per-cell probe scores at the headline layer |
| `verbalized_examples.txt` | derived | every CoT the verbalization regex matched, with the matched phrases, **for hand auditing** |
| `analyze.log` | log | stdout of `analyze.py` |

Per-shard files (`*.shardK.*`) are excluded because they are merged into the files above.

## Status notes

* Pilot Qwen3-32B: 7 of 8 shards finished (35 of 40 items).
* Pilot Qwen3-14B was re-run separately (`modal_14b.log`) and is complete.
* The Modal logs include the workspace's app URLs. They contain no credentials.
