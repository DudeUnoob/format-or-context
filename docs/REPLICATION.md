# Replication

There are three levels of replication. Each one costs more and verifies more than the one before.

| level | what it checks | needs | time |
|---|---|---|---|
| A. Re-analyze | probes, effects and figures from the released transcripts and activations | CPU, about 1 GB disk | about 1 min per model |
| B. Regenerate | CoT sampling and activation caching from the released prompts | Modal (or GPUs up to 1×H100) | hours |
| C. Rebuild data | source sampling, rewriting and judging of the v2 items | Modal H100 for gpt-oss-120b, HF access to WildChat | about 1–2 h |

> The scaffold in `src/foc/` has its own, separate reproduction notes in
> [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Those cover the offline stimulus-design pilot, not
> the results in this repo.

## Setup

```bash
python -m venv .venv            # on Windows we used --system-site-packages to reuse a CUDA torch
.venv/Scripts/python -m pip install -r requirements.txt     # (bin/python on Linux/macOS)
```

## A. Re-analyze (verified bit-exact)

```bash
python scripts/fetch_activations.py          # -> results/**/acts.npz from release activations-v1
python src/analyze.py --res-dir results/v2/Qwen3-32B      # repeat per model; pilot: results/Qwen3-32B
python src/compare.py v2                     # -> results/v2/fig_scale.png, scale_table.csv, fig_focus.png
python src/compare.py                        # -> results/fig_scale.png, scale_table.csv (pilot)
```

On 2026-12-08, re-running `analyze.py` on `results/v2/Qwen3-1.7B` reproduced the committed
`summary.json` and `layer_sweep.csv` byte-for-byte. The analysis is deterministic: every random
state is seeded with 0.

Useful variations:
* `--layer L` sets the headline layer. Choose from the probed layers in `run_config.json`.
* `--C 0.01` changes the logistic-regression regularization (the default is 0.1).
* To change the verbalization rule, edit `VERBAL` in `src/analyze.py`, re-run, and check
  `verbalized_examples.txt`.

Without the activations you can still re-derive everything that doesn't use them (verbalization
rates, truncation, the regex audit) from `transcripts.jsonl`.

## B. Regenerate transcripts and activations

Requires a Modal account (`modal setup`). The Modal CLI runs locally and everything else runs in
the containers defined in `modal_app.py`. Volumes are created on first use.

```bash
modal run modal_app.py --models Qwen/Qwen3-1.7B --smoke                       # 10 items, end-to-end check
modal run modal_app.py --dataset v2 --samples 2 --shards 10 --batch 8          # main study, all 4 sizes
modal run modal_app.py                                                         # pilot: 3 samples, 8 shards
modal run modal_app.py --dataset v2 --analyze-only                             # merge + analyze only
modal volume get eval-awareness-results v2/Qwen3-32B/acts.npz results/v2/Qwen3-32B/
```

Sampling is stochastic: T = 0.6, the seed is `0 + shard`, and batched left-padded generation is
used. Exact transcripts will **not** reproduce across GPU types, batch sizes or library versions.
The test of replication is whether the effects fall within the reported CIs. The Modal image
installs unpinned `torch` / `transformers>=5`; see `requirements.txt` for the versions we used locally.

Generation can also run locally on one GPU:
`python src/generate.py --model Qwen/Qwen3-1.7B --samples 2 --max-new 2048 --items data/items_v2.json --out-dir results/local/Qwen3-1.7B`.

## C. Rebuild the v2 dataset

```bash
huggingface-cli login       # WildChat-1M requires accepting its terms on the Hub
modal run modal_app.py::build_data      # -> data/items_v2.json, data/items_v2_all_candidates.jsonl
```

There are two known gaps:
1. vLLM sampling with gpt-oss-120b is seeded but not guaranteed bit-stable across versions.
2. **Item-number re-randomization in the benchmark labels was a manual post-step and is not in the
   repo.** The rewriter wrote "Question 12" almost every time, and the numbers were then
   re-drawn. A fresh build will show the original numbers.

## What to record if you replicate

Record the model revisions (HF commit hashes; we did not pin these, which is a gap), GPU type,
library versions, `run_config.json`, and the per-cell verbalization counts. Report effects at the
mid-depth layer *and* the full layer sweep.
