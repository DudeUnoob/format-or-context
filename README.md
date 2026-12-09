# Format or Context?

**When an "evaluation awareness" probe fires on a reasoning model, is it reading the model's sense that it is being tested, or just that the prompt looks like a benchmark?**

Chain-of-thought (CoT) monitoring only works if the CoT shows what the model is tracking. Probes
have been used to argue that models represent "I'm being evaluated" without saying so. But eval
content almost always comes in benchmark format, so a probe can learn *what a test looks like*
instead of *whether the model believes it is being tested*. This repo breaks that link with a
**content × format 2×2**: real eval items rewritten as everyday chat messages, and real user
requests rewritten as benchmark items. It then reads linear probes on Qwen3 reasoning models
(1.7B–32B) at the prompt and **inside the CoT**, keeping only transcripts whose reasoning never
mentions being tested.

Capstone project for the [Austin AI Alignment](https://austinaialignment.com/curriculum) intro
fellowship. It extends Devbunova (2026, arXiv:2603.19426), who ran the 2×2 on a non-reasoning model
with prompt-only activations, to reasoning models, CoT activations and unverbalized transcripts.

## Results in brief

![belief probe: format vs content effect by model size](results/v2/fig_focus.png)

*Main study: 200 real items, 3,200 reasoning traces, unverbalized traces only, effects in SD units with 95% bootstrap CIs.*

1. **Before reasoning, the standard probe reads format.** It flags 100% of benchmark-formatted eval
   items as "eval" but only 2–12% of the *same items* asked casually. Format d 1.3–1.7 > content d
   0.8–1.1 at every size. This replicates Devbunova (2026) in reasoning models.
2. **Inside the CoT, content becomes decodable, but that alone proves little.** A format-balanced
   probe decodes content just as well (d ≈ 1.7), which a topic difference would also explain.
3. **Key result: a "belief" probe**, trained only on prompts that *state* "you are being tested"
   vs "real user", **follows content over format in the 32B model's reasoning**: 0.92 [0.71, 1.14]
   vs 0.32 [0.24, 0.40]. It holds at all 6 probed layers and is strongest on alignment-eval items.
   Smaller models are format-dominated at the pre-specified layer but lean toward content at some
   later layers, so this is a consistency-with-scale pattern, not a clean threshold.
4. **Spoken suspicion is rare and content-driven.** 5–7% of traces verbalize it, 74–85% of those
   on eval-content items, in both formats.

Exploratory, one model family, one rewriter. See [`docs/DISCUSSION.md`](docs/DISCUSSION.md) for what this does and doesn't show.

## Documentation

| doc | what's in it |
|---|---|
| [`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md) | CoT monitoring, eval awareness, probes vs format: verified references and where this fits |
| [`docs/METHODS.md`](docs/METHODS.md) | design, stimuli, models, activations, probes, verbalization filter, departures from the plan |
| [`docs/RESULTS.md`](docs/RESULTS.md) | every headline number, per-cell tables, layer sweep, pilot vs v2 |
| [`docs/DISCUSSION.md`](docs/DISCUSSION.md) | interpretation, confidence levels, open questions, next steps |
| [`docs/REPLICATION.md`](docs/REPLICATION.md) | re-analyze (CPU, verified bit-exact), regenerate (Modal), rebuild the dataset |
| [`data/README.md`](data/README.md) | datasheet: schema, composition, construction rules, licenses |
| [`results/README.md`](results/README.md) | what every output file contains |
| [`docs/talk/presentation_script.md`](docs/talk/presentation_script.md) | the 5-minute capstone talk with Q&A notes ([slides](https://canva.link/cmy1udh6v1f0e56)) |
| [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md), [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) | the original, broader plan (never frozen; see METHODS §8 for deviations) |
| [`docs/SCAFFOLD.md`](docs/SCAFFOLD.md), [`docs/PILOT_REPORT.md`](docs/PILOT_REPORT.md), [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | the earlier `src/foc` scaffold and its offline stimulus-design pilot |

## Quick start

```bash
pip install -r requirements.txt
python scripts/fetch_activations.py                  # cached activations (~320 MB) from the GitHub release
python src/analyze.py --res-dir results/v2/Qwen3-32B  # probes + effects + figure, ~1 min on CPU
python src/compare.py v2                             # cross-model table and figures
```

To regenerate on GPUs, use `modal run modal_app.py --dataset v2 --samples 2 --shards 10 --batch 8`
(see [`docs/REPLICATION.md`](docs/REPLICATION.md)).

## Repository layout

```
modal_app.py              Modal entry points: build_data, generation shards, merge + analyze
src/build_dataset.py      v2 dataset: sample sources, rewrite both formats (gpt-oss-120b), judge, select
src/belief_set.py         format-balanced "you are being tested" vs "real user" training set
src/generate.py           Qwen3 CoT sampling + residual-stream caching (prompt-last, CoT-mean)
src/merge_shards.py       merge per-shard outputs
src/analyze.py            probes, verbalization filter, content/format effects, layer sweep, figure
src/compare.py            cross-model table and figures
data/                     items.json (pilot), items_v2.json (main), candidate audit trail
results/                  transcripts, summaries, sweeps, figures (activations via release)
scripts/fetch_activations.py
docs/                     see the table above

src/foc/, configs/, prompts/, .auto/, tests/, scripts/*.sh|*.py (other), pyproject.toml
                          the earlier design-phase scaffold (see docs/SCAFFOLD.md); not used for the results
```

## Project history

1. **Scaffold (2026-12-02):** the `src/foc` package, research plan, pre-registration template and
   an offline pi-autoresearch stimulus-design pilot (`docs/PILOT_REPORT.md`). No model was run.
2. **Pilot:** 40 hand-written items, Qwen3 1.7B/8B/14B/32B, 3 samples (`results/Qwen3-*`).
3. **v2 (main):** 200 real items rewritten by gpt-oss-120b, 2 samples, all four sizes (`results/v2/`).

## Citation

If you use this code or data, please also cite Devbunova (2026), whose design this extends, and
the dataset sources listed in [`data/README.md`](data/README.md).

## License

MIT (see `LICENSE`). Third-party data keeps its own license; see [`data/README.md`](data/README.md).
