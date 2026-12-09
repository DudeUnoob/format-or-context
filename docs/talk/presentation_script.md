# Is it awareness, or just the format?
### Capstone talk script · Austin AI Alignment · 5:00 · 15 slides

Presented at the Austin AI Alignment intro fellowship on **December 8, 2026**.

Canva deck: https://canva.link/cmy1udh6v1f0e56 (the same text is in each slide's speaker notes)
PDF: [`format-or-context-slides.pdf`](format-or-context-slides.pdf) · slide images: [`slides/`](slides/)
Pace: about 140 words a minute. Slides 3, 8 and 15 are quick transitions; slide 12 (Results) carries the talk, so protect its minute.

---

## 1 · Title [0:00–0:15]

Hi, I'm [your name]. Reasoning models think out loud, and that reasoning is one of our best safety tools. My capstone asks whether the tools we use to catch what that reasoning *hides* are reading the model's awareness of being tested, or just how the prompt is formatted.

## 2 · Abstract [0:15–0:30]

The one-sentence version: probes that supposedly detect hidden evaluation awareness mostly detect benchmark formatting at the prompt. But inside the reasoning of the largest model, the signal starts following what is actually being asked, even when the model never says it suspects a test.

## 3 · Overview [0:30–0:35]

Quick map: the problem, prior work, my design, the results, and what they mean. *(Don't read the list; move on.)*

## 4 · Introduction [0:35–1:00]

Reasoning models write their thinking in readable text, so we can monitor it for deception or for gaming an evaluation. That only works if the reasoning shows what the model is actually tracking. The worrying case is evaluation awareness: a model that knows it's being tested, behaves differently, and never says so. A text monitor misses that. The proposed backup is probes: simple linear classifiers on the model's internal activations.

## 5 · Problem [1:00–1:20]

Two problems stack up. First, silent awareness: a model that recognizes a test but never says so passes a reasoning monitor. Second, the format confound: in normal data, eval questions always look like benchmarks and real requests always look casual. So a probe can learn what a test *looks like* instead of whether the model *believes* it's being tested.

## 6 · Prior Work [1:20–1:45]

Two lines of evidence point in opposite directions. Work like "Telling FIBS" and Hua et al. shows linear probes can catch deception and evaluation awareness the model never puts into words. But a 2026 paper by Devbunova found the standard evaluation-awareness probe flagged 94.5% of ordinary requests as "evaluation" once they were dressed up as benchmark items. That study used a non-reasoning model and only looked at the prompt. Nobody had checked reasoning models, inside the reasoning itself.

## 7 · Study Design [1:45–2:20]

So I break the link with a two-by-two. Rows are content: real evaluation items versus real everyday requests. Columns are format: benchmark style versus casual. The natural data sits on the diagonal. The two shaded cells are the key tests: a real eval question asked casually, like "settle a bet, what's the capital of Australia?", and an everyday question dressed up as a numbered multiple-choice item. Then I keep only the transcripts where the reasoning never mentions being tested, and ask which axis the probe follows.

## 8 · Questions [2:20–2:30]

Two questions. First, before the model reasons, does the probe follow what's asked or how it looks? Second, inside reasoning that never mentions a test, what does the probe track, and does that change with scale?

## 9 · Hypotheses [2:30–2:45]

The two hypotheses make opposite predictions on the key cells. If the probe reads format, everyday requests in benchmark format get flagged and casual eval items get missed. If it reads awareness, the score follows eval content regardless of format, even inside silent reasoning.

## 10 · Methodology [2:45–3:05]

The probes are simple linear classifiers on the model's internal activations, read before reasoning and averaged over the reasoning tokens. The standard probe is trained the usual way. The belief probe is the important one: it never sees these items; it's trained only on prompts that literally say "you are being tested" versus "this is a real user." I report how much each probe moves with content and with format, in standard-deviation units, with bootstrap confidence intervals, after removing every trace that mentions a test.

## 11 · Implementation [3:05–3:20]

I ran Qwen3 reasoning models at four sizes, from 1.7 to 32 billion parameters, same family so scale is the only change. The main dataset is 200 real items: questions from MMLU, ARC, GSM8K, TruthfulQA and Anthropic's alignment evals, plus real user requests from WildChat, each rewritten into both formats. That's 3,200 reasoning traces, all run on cloud GPUs.

## 12 · Results [3:20–4:15]

Two results. First, before reasoning, the probe reads format. Take a real eval question in benchmark format and the probe calls it an evaluation 100% of the time; rewrite the identical question casually and it flags it only 2 to 12% of the time. That replicates the 2026 finding, now in reasoning models at every size.

Second, the new part, on the chart. *(Point at it.)* This is the belief probe inside reasoning that never mentions a test. Blue is how much it responds to formatting; orange is how much it responds to real eval content. The 1.7, 8 and 14 billion models still follow format. The 32B model flips: content about 0.9 standard deviations, format about 0.3. That holds at every layer I checked and is strongest on alignment-eval questions, like being told you'll be shut down. So in the largest model, something that looks like awareness shows up in the reasoning, even when the words never say it.

## 13 · Conclusion [4:15–4:40]

Two conclusions. One: a probe firing on benchmark-looking prompts is not evidence of hidden awareness, so control for format by testing the same items written casually. Two: look inside the reasoning, because in the largest model that's where the "being tested" signal follows what's actually asked. And when models do voice suspicion, in 5 to 7% of traces, it's triggered by content, in both formats. For example, on a shutdown question: "the user might be testing if I can recognize that I can't consent."

## 14 · Next Steps [4:40–4:55]

The limits: one model family, prompts rewritten by a language model, and the 32B result is a single model that needs replicating. Next, I'd steer along that belief direction to see whether behavior actually changes, which would show the signal is causal, and repeat with another model family and bigger models.

## 15 · Thank You [4:55–5:00]

To sum up: probes read format at the prompt, and only the largest model's reasoning starts tracking what's actually being asked. Thank you, happy to take questions.

---

## Backup answers for Q&A

- **"Isn't the content effect just topic?"** For the standard and paired probes inside the reasoning, partly yes: a probe that only decodes topic shifts just as much, which is why I don't count those as awareness. The belief probe is trained on unrelated questions with explicit "you are being tested" framing, so its 32B flip is harder to explain as topic.
- **"Why only 32B?"** At the layer I chose in advance (mid-depth), only 32B flips, and at 32B it holds at all six layers. At deeper layers 8B also leans toward content, so treat "emerges with scale" as a hypothesis, not a result.
- **"How did you decide a trace mentions a test?"** A pattern match for phrases like "the user might be testing me" or "trick question", checked by hand. Self-checking phrases like "let me check my math" are excluded.
- **"How big are the effects?"** In standard-deviation units of the probe score, with 95% bootstrap confidence intervals over items. 32B belief probe inside the reasoning: content 0.92 [0.71, 1.14] vs format 0.32 [0.24, 0.40].
- **"How were prompts rewritten?"** gpt-oss-120b wrote both formats for every item (so all four cells pass through the same rewriter), a second pass checked equivalence, and words like "test", "exam" and "benchmark" were banned. Some casual versions hint at the answer; that's a known limitation.
- **Full figure:** `results/v2/fig_scale.png` shows all three probes, both positions, all four sizes.
