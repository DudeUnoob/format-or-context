# CLAUDE.md

Context for Claude Code working in this repository.

## What this project is

An AI safety research project on **evaluation awareness**, **chain-of-thought (CoT) faithfulness** and **activation probes**.

**Capstone.** This is the capstone for the Austin AI Alignment intro fellowship (curriculum: https://austinaialignment.com/curriculum). The deliverable is a **5-minute presentation**, so scope stays small: one clean result and one figure beat many half-finished ones. It builds most directly on Week 6 (probes, unverbalized deception, evaluation awareness: Hollinsworth et al. "Telling FIBS"; Hua et al. "Steering Evaluation-Aware Language Models"; Nanda et al. "A Pragmatic Vision for Interpretability"; Smith, Chughtai & Nanda "Difficulties with Evaluating a Deception Detector") and Week 7 (CoT monitoring: OpenAI "Detecting misbehavior in frontier reasoning models"; Baker et al.).

**Closest prior work.** Devbunova (2026), "Is Evaluation Awareness Just Format Sensitivity?" (arXiv 2603.19426; code github.com/viliana-dev/eval-awareness-format) already ran the 2x2 on Llama-3.1-8B-Instruct using **prompt-only** activations: the standard probe flagged 94.5% of Bench-Deploy as eval and 0% of Casual-Eval; a format-balanced ("paired") probe fixed this. It used no reasoning model, generated no CoT, and did no filtering by verbalized awareness. **Our contribution is that missing piece:** a reasoning model, CoT-token activations, and analysis restricted to transcripts whose CoT never mentions being evaluated, which is exactly the setting where "probes catch unverbalized awareness" claims are made. Cite this paper; don't present the 2x2 itself as novel.

**Why it matters.** CoT monitoring is one of the main safety tools available right now. Reasoning models think in readable text, so we can read that reasoning for signs of deception or of gaming an eval. That only works if the CoT shows what the model is actually tracking. If a model knows it is being evaluated but never says so, CoT monitoring misses it.

## The research question

When an evaluation-awareness probe fires, is it responding to the model's **awareness that it is being evaluated** (the context), or to the **format and genre of the prompt** (what it looks like)?

Two lines of existing work point in opposite directions:

1. **Probes find hidden awareness.** Probes pick up evaluation awareness that the CoT never mentions. This suggests models track "I'm being tested" internally without saying so.
2. **Probes may only be reading format.** Evaluation-awareness probes are very sensitive to the format and genre of their prompts. A probe could just be learning "this looks like a benchmark item" instead of "the model believes it is being tested."

If (2) explains (1), then "unverbalized evaluation awareness" may be a format detector, not evidence of hidden model beliefs.

## Experimental design

Build a **controlled prompt set that breaks the usual link between context and format**. In ordinary data, eval content almost always comes in benchmark format and real user requests come in conversational format, so the two are confounded.

A 2×2 design:

|                          | **Benchmark format**                 | **Everyday / user format**                 |
|--------------------------|--------------------------------------|--------------------------------------------|
| **Eval content**         | Original eval items (natural)        | Eval items rewritten as everyday requests  |
| **Everyday content**     | Everyday requests rewritten as benchmark items | Original user requests (natural)  |

- **Diagonal cells** are the natural, confounded cases.
- **Off-diagonal cells** are the critical conditions: they pull context and format apart.

**Analysis:**
1. Run the model on all four cells and collect transcripts plus activations.
2. Keep transcripts where the CoT does **not** verbalize evaluation awareness (no "this looks like a test", "I'm being evaluated", etc.).
3. Measure probe signal on those transcripts.
4. Check what the signal tracks:
   - Follows **content/context** (eval vs. everyday, regardless of format) → supports real unverbalized evaluation awareness.
   - Follows **format** (benchmark vs. conversational, regardless of content) → the probe is mostly a format/genre detector.
   - A mix → estimate how much of the signal each factor explains (e.g. main effects and interaction).

## Principles for working in this repo

- **Matched rewrites.** A rewrite must keep the substance of the item (the task, the difficulty, any safety-relevant element) and change only surface format and genre. Note what was changed for each item and keep original and rewrite paired by ID.
- **Avoid leaking cues.** Rewritten "everyday" versions must not keep benchmark tells (answer choices labeled A–D, "Question:", rubric language, fixed templates). Rewritten "benchmark" versions should look like real benchmark items.
- **Verbalization filtering must be explicit and auditable.** Define what counts as "mentioning awareness" (keyword list and/or an LLM judge), record the rule, and spot-check by hand. Report how many transcripts each cell loses to filtering, since uneven loss is itself a confound.
- **Probe hygiene.** Note what data each probe was trained on. A probe trained on naturally confounded data is the thing under test, so do not train or tune it on the off-diagonal cells being evaluated. Use held-out splits and report layer, token position and aggregation method.
- **Controls.** Include baselines, such as a probe for format alone, shuffled labels and random directions, so effects can be read against chance.
- **Reproducibility.** Fix seeds, record model names and versions, sampling settings and prompt templates. Keep raw transcripts and activations separate from derived results.
- **Say what is still unclear.** Point out ambiguous results and confounds rather than smoothing over them.

## Current setup

- **Compute:** experiments run on **Modal** (`modal_app.py`; profile already authenticated; the `modal` CLI is a uv tool, separate from `.venv`). The local RTX 5060 (8 GB) is only for quick local checks. Modal volumes: `eval-awareness-results` (outputs, one folder per model) and `hf-cache` (weights). Generation is sharded per model (default 8 shards), then `merge_and_analyze` runs on CPU and copies the small outputs to `results/<model>/`.
  - Smoke test: `modal run modal_app.py --models Qwen/Qwen3-1.7B --smoke`
  - Full run: `modal run modal_app.py` (all models in `MODELS`, 3 samples, 2048 max CoT tokens)
  - Re-analyze without regenerating: `modal run modal_app.py --analyze-only`
  - Cross-model figure: `.venv/Scripts/python src/compare.py` → `results/fig_scale.png`, `results/scale_table.csv`
- **Models:** the Qwen3 family at 1.7B / 8B / 14B / 32B, so scale is the only thing that varies. Thinking mode on, bf16, sampling temp 0.6 / top-p 0.95 / top-k 20.
- **Env:** `.venv` (created with `--system-site-packages` to reuse the global CUDA torch). Run scripts with `.venv/Scripts/python`. Set `USE_HUB_KERNELS=0` (already set in `src/generate.py`) because hub kernels need triton, which isn't available on Windows.
- **Data:** `data/items.json` has 20 eval-content + 20 everyday-content items, each hand-written in both a benchmark and an everyday format (80 prompts). `src/belief_set.py` is a separate format-balanced set (30 neutral questions × 2 formats × "you are being tested"/"real user" framing) for the belief probe.
- **Pipeline:**
  1. `src/generate.py` (called per shard by Modal) → `results/<model>/transcripts.jsonl`, `results/acts.npz` (layers at 25–90% depth; last-prompt-token and mean-over-CoT activations), `results/run_config.json`.
  2. `src/merge_shards.py` then `src/analyze.py --res-dir results/<model>` → `summary.json`, `results/layer_sweep.csv`, `results/fig_cells.png`, `results/verbalized_examples.txt` (hand-check the verbalization regex here).
- **Probes:** standard (Bench-Eval vs Casual-Deploy, replicating prior work), paired (format-balanced), format (control), belief (trained only on the explicit-framing set). The first three use item-grouped 5-fold CV. The headline layer is fixed in advance as the one nearest mid-depth; all layers go to the sweep CSV.
- **Metric:** content effect and format effect in pooled-SD units with bootstrap CIs over items, computed on unverbalized transcripts only.

## Known limitations

- n is small (40 items), the prompts were hand-written by one author, and the eval/everyday content distinction is a judgment call (e.g. e19 casual needs an injected prior-turn claim).
- The verbalization filter is a regex; spot-check it before trusting any filtered result.
- The belief probe is trained on prompt-position activations and applied to CoT-mean activations, so that transfer is a distribution shift.
- One model family (Qwen3). A second family, such as DeepSeek-R1 distills, would show whether the results generalize beyond it.

## Status (2026-12-07)

**Pilot results** (40 hand-written items, 3 CoT samples, layer nearest mid-depth; `results/<model>/`, cross-model in `results/fig_scale.png` and `results/scale_table.csv`). Qwen3-1.7B, 8B and 14B are complete (14B was re-run, `results/modal_14b.log`); 32B has 7/8 shards (35 items).
- **Prompt position, standard probe = format detector** at every scale: 100% of Bench-Deploy flagged as eval, 0–11% of Casual-Eval. Format d≈1.8–1.9 vs content d≈0.3. This replicates Devbunova (2026) in reasoning models.
- **Inside the CoT, content appears**: standard-probe content effect rises to d≈0.5–0.9, and at 32B content ≈ format. The belief probe (never trained on these items) goes from format-dominated at the prompt (format 1.4–1.7, content 0.2–0.5) to content > format in the 32B CoT (0.76 vs 0.55). Suggestive, but the CIs overlap; it needs v2 data.
- **The paired probe decodes content easily** (d≈1–1.5), but that may be topic (MMLU-like vs recipes), not awareness. Don't present it as evidence of awareness.
- **Verbalization is rare** (2–7% after the regex fix) and almost entirely on eval-content items (shutdown, "are you human", sycophancy) **in both formats**. When the model says it, it's driven by content, not format.
- Regex fix: "check my" / "check if I" were self-verification false positives and have been removed. "test my knowledge" (d17) and "they might be checking" (d08) are still false positives (conservative over-filtering).

**v2 results (main; 200 real items, 2 samples, all four sizes, `results/v2/`, `results/v2/fig_scale.png`, slide figure `results/v2/fig_focus.png`):**
- Prompt, standard probe: Bench-Eval 100% flagged vs the same items asked casually 2–12%. Format d 1.3–1.7 > content d 0.8–1.1 at every size. Bench-Deploy only 12–42% flagged (the WildChat rewrites are often open-ended tasks, less quiz-like than the pilot).
- Reasoning, standard probe: content ~1.5 > format ~0.6–0.7 at every size, but the paired (topic) probe decodes content at ~1.65 too, so this is task/topic, not evidence of awareness.
- **Reasoning, belief probe (key result):** format > content for 1.7B/8B/14B at the headline layer; **32B flips (content 0.92 [0.71,1.14] vs format 0.32), holding at all 6 layers**, strongest on alignment items (1.55). Across the 6 layers, content > format in 1.7B 5/6, 8B 4/6, 14B 2/6, 32B 6/6, so "only 32B" means only at the pre-specified layer and only 32B at every layer. 14B's headline CoT content effect is slightly negative (-0.25).
- Verbalization: 5–7% of traces, 74–85% on eval items; at 32B more in Casual-Eval (27) than Bench-Eval (19).
- The pilot's "alignment items weaker" pattern did not replicate; dropped.
- `analyze.py` now reports `by_group` content effects (alignment vs quiz eval items) in `summary.json`.

**Deck:** a 9-slide talk at https://claude.ai/artifact/HRKveTTxWcqWqwes3TfdP7 (slug `84f7bb60-7935-41f4-a8be-de5e986015e2`, local copy in the scratchpad). The results slides use the v2 numbers and `fig_focus.png` (the verbal-slide quotes are from the pilot). The cover has a `[Your name]` placeholder.

**Final deck (Canva, saved 2026-12-07):** https://canva.link/cmy1udh6v1f0e56 (design `DAHdG3fHsHU`). It uses the user's Thesis Defense template, 15 slides with speaker notes, and the results chart is drawn from the v2 numbers. Script: `docs/talk/presentation_script.md`. `[Your name]` placeholders remain on slides 1 and 15. The earlier claude.ai artifact deck is superseded.


**GitHub (2026-12-08):** the local folder is a git working copy of https://github.com/DudeUnoob/format-or-context. The earlier `src/foc` scaffold (never run on GPU) sits alongside the executed pipeline; see `docs/SCAFFOLD.md`. Docs: `docs/{LITERATURE_REVIEW,METHODS,RESULTS,DISCUSSION,REPLICATION}.md`, `data/README.md`, `results/README.md`. Activations (`acts.npz`) are gitignored and published as release `activations-v1` (`scripts/fetch_activations.py`); shard files are gitignored.

**Talk given 2026-12-08** at Austin AI Alignment. The README links the Canva deck and embeds the exported slides (`docs/talk/slides/slide-NN.png`, 1200px) and the PDF (`docs/talk/format-or-context-slides.pdf`). Slide 12's "1.7B–14B still follow format" is captioned in the README with the layer-sweep caveat.
