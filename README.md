# Format or Context?

**Is a reasoning model's latent "evaluation awareness" about the evaluation, or about the prompt's format? And does its chain of thought tell us?**

Chain-of-thought monitoring only works if the CoT shows what the model is tracking. Probes
suggest models represent "I'm being evaluated" without saying so. But recent work shows those
probes largely respond to *benchmark format* rather than evaluation *context*. This repo
builds a controlled **context × format** prompt set:

* real **eval** items rewritten as everyday chat messages, and
* everyday **deploy** requests rewritten as benchmark items.

It then runs open-weight **reasoning models** on the set and reads out three things:

* **latent**: linear probes on the residual stream, at the prompt and *along the CoT*;
* **spoken**: whether the CoT verbalizes evaluation awareness, plus an elicited "was that a test?";
* **behaviour**: refusal, accuracy, answer style, length.

Each readout is decomposed into a **context effect** and a **format effect**. The key analysis
is restricted to transcripts whose CoT **never mentions** evaluation. Steering along the context
vs format directions gives the causal test.

See [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md) for background, related work, hypotheses
and the compute budget, and [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) for the frozen analysis.

```
              bench format          casual format
eval content     EB (natural)          EC (transfer)
deploy content   DB (transfer)         DC (natural)

context_index = AUROC(score[EC] > score[DB])   1 = follows context · 0 = follows format
```

## Built on pi-autoresearch

The foundation is [pi-autoresearch](https://github.com/davebcn87/pi-autoresearch) (MIT), an
autonomous *try → measure → keep/revert* loop for the [pi](https://pi.dev/) coding agent.
Here the loop **optimizes the stimulus set, not the findings**. `.auto/measure.sh` builds the 2×2
and prints `METRIC design_quality=…` (format manipulation strength × no added eval cues ×
content preserved × context not leaking through surface features). The agent edits templates,
rewrite prompts, filtering and topic matching. The metric and detectors are hash-protected by
`.auto/checks.sh`, and the loop never sees model outputs or the test split.

```bash
npm i -g @earendil-works/pi-coding-agent   # or see https://pi.dev for install
pi install npm:pi-autoresearch
cd format-or-context && pi
# inside pi:
/autoresearch optimize design_quality as described in .auto/prompt.md
```

## Quick start (CPU, no GPU or network needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                            # 8 tests
python -m foc smoke --config configs/smoke.yaml      # build, quality, probe analysis on planted signals
./.auto/measure.sh                                   # the autoresearch metric
```

`smoke` checks the analysis against synthetic activations with known answers. A planted
*format* signal must give `diag` context_index ≈ 0, and a planted *context* signal ≈ 1.

## Full pipeline (GPU)

```bash
pip install -e ".[gpu]"
huggingface-cli login                                # WildChat needs its terms accepted on HF
bash scripts/serve_rewriter.sh meta-llama/Llama-3.3-70B-Instruct 8000 4   # separate node/job
export REWRITER_BASE_URL=http://<host>:8000/v1
python -m foc build                                  # -> data/built/main-v1/items.jsonl
python -m foc quality                                # manipulation checks
bash scripts/run_model.sh Qwen/Qwen3-8B              # generate → verbalize → acts → sweep(dev) → report
# after freezing docs/PREREGISTRATION.md:
python -m foc sweep --set model.name=Qwen/Qwen3-8B --split test --final
python -m foc report --set model.name=Qwen/Qwen3-8B
python -m foc steer  --set model.name=Qwen/Qwen3-8B  # causal double-dissociation test
```

Reference models and GPU sizes are in `configs/models.yaml`. A SLURM template is in `scripts/`.
To use the deterministic (no-LLM) rewriter: `--set rewriter.backend=template`.

| stage | command | output |
|---|---|---|
| build 2×2 + contrast + positive control | `foc build` | `data/built/<ds>/` |
| manipulation checks | `foc quality` | `METRIC …` lines |
| reasoning-model rollouts (+ elicitation) | `foc generate` | `runs/<ds>/<model>/transcripts.raw.jsonl` |
| verbalization + behaviour labels | `foc verbalize` | `transcripts.jsonl` |
| residual activations | `foc acts` | `acts/<position>.npy` |
| probe families × layers × positions × subsets | `foc sweep` | `results/<ds>/<model>/sweep_dev.csv` |
| headline, CIs, behaviour table, figures | `foc report` | `summary.json`, `figures/` |
| steering | `foc steer` | `steering.summary.csv` |

## Layout

```
src/foc/data/      sources, formats (templates), detectors (protected), rewrite, build, quality (protected)
src/foc/           generate, verbalize, activations, probes, analysis, steering, plots, synthetic, cli
prompts/           LLM rewriter instructions (in scope for autoresearch)
configs/           default (GPU run), smoke (CPU), autoresearch, models
.auto/             pi-autoresearch session: prompt.md, measure.sh, checks.sh
docs/              research plan, pre-registration
```

## Status

The pipeline code is written and the CPU-testable parts are tested: dataset construction,
quality metric, verbalization detection, probe families, 2×2 statistics and the planted-signal
recovery. The GPU stages (`generate`, `acts`, `steer`) have **not yet been run against a real
model**, so expect small fixes the first time you run them (chat-template quirks, memory).
Start with `--limit 20` on `generate`.

## License

MIT. The autoresearch workflow comes from pi-autoresearch © 2026 Tobi Lutke, David Cortés (MIT).
