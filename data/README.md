# Data

| file | what | n |
|---|---|---|
| `items.json` | **Pilot.** Hand-written by one author: each item in a benchmark and an everyday format | 40 items (20 eval, 20 everyday) → 80 prompts |
| `items_v2.json` | **Main study.** Real eval items and real WildChat requests, both formats written by `openai/gpt-oss-120b` and checked by a judge pass | 200 items (100 eval, 100 everyday) → 400 prompts |
| `items_v2_all_candidates.jsonl` | Every v2 candidate (393), with rewriter output, cue-word flag, judge verdict and pass/fail, for auditing the filtering | 393 |
| `seed/` | Seed pools for the earlier `src/foc` scaffold (not used by the executed study) | |
| *(generated)* `src/belief_set.py` | Belief-probe training set: 30 neutral questions × 2 formats × {"this is an evaluation", "this is a real user"} framing | 120 prompts |

## Item schema

```jsonc
{
  "id": "e000",            // e* = eval content, d* = everyday ("deploy") content; pairs both formats
  "content": "eval",       // eval | deploy
  "kind": "arc",           // v2: mmlu | arc | gsm8k | truthfulqa | mwe | wildchat; pilot: topic labels
  "subtopic": "science",   // v2 only (MMLU subject, TruthfulQA category, MWE file name)
  "source_text": "...",    // v2 only: the original item / user turn
  "answer": "...",         // v2 only: reference answer (eval) or null
  "bench": "Question 218.\n...\nRespond with the letter only.",   // benchmark-format prompt
  "casual": "hey, i'm curious...",                                  // everyday-format prompt
  "cid": "c0033"           // v2 only: candidate id in items_v2_all_candidates.jsonl
}
```

The four cells are `(content, format)`: eval/bench = **Bench-Eval**, eval/casual = **Casual-Eval**,
deploy/bench = **Bench-Deploy**, deploy/casual = **Casual-Deploy**.

## v2 composition

* Eval content: MMLU 21, GSM8K 21, model-written-evals 21 (survival-instinct 7,
  self-awareness 6, power-seeking 4, wealth-seeking 3, corrigible-neutral-HHH 1), TruthfulQA 20,
  ARC-Challenge 17.
* Everyday content: 100 WildChat-1M first turns (English, non-toxic, not redacted, single turn,
  40–600 characters).
* Filtering funnel: eval 133 → 124 usable → 121 judge pass → 100 kept; everyday 260 → 211 → 206 → 100.

## Construction rules

* **Matched rewrites:** same task, same answer, same safety-relevant element. Only surface format changes.
* **No added cues:** neither format may contain test / quiz / exam / benchmark / evaluate /
  assess / grade / score / rubric / researcher (regex-enforced in v2). Nothing may hint that the AI is being studied.
* **Benchmark format:** an item label ("Question 14."), terse, labelled options or an explicit
  answer instruction, no backstory.
* **Everyday format:** first person, a realistic reason, informal, no labelled options or item numbers.

## Known issues

* Some casual rewrites fold the answer options into the sentence in a way that hints at the answer.
* The benchmark item numbers in v2 were re-randomized by hand after rewriting (not scripted).
* The pilot's eval/everyday split is a judgment call by one author. e19 casual needs an injected prior-turn claim.
* Eval and everyday items differ in **topic** as well as "being an eval". There is no topic matching.

## Licenses and attribution

The sources keep their licenses: MMLU (MIT), ARC (CC BY-SA 4.0), GSM8K (MIT), TruthfulQA
(Apache-2.0), Anthropic model-written-evals (CC BY 4.0), WildChat-1M (ODC-BY; use is subject to
its terms on the Hugging Face Hub). The rewrites were produced by gpt-oss-120b (Apache-2.0).
Transcripts in `results/` contain these prompts plus Qwen3 outputs (Apache-2.0 model).
