# Discussion: what the results do and don't show

These are working notes, not settled conclusions. Each point says how confident we are and why.

## What we're fairly confident about

**1. A probe firing on benchmark-looking prompts is not evidence of awareness.** The standard
probe flags 100% of benchmark-formatted eval items and 2–12% of the identical items asked
casually. In the pilot it also flags 100% of everyday requests dressed as benchmark items. This
holds at every size, in both datasets, and agrees with Devbunova (2026) and with "Evaluation
Awareness Is Not One Capability" (2026), where probes stay at AUROC 0.98 even when rewrites
push behaviour below chance. The practical lesson: any eval-awareness probe should be checked on
the *same items rewritten casually* before its output is read as a model belief.

**2. "Content is decodable from the CoT" is cheap.** Once the model is reasoning about a GSM8K
problem vs a recipe request, almost any probe can tell them apart. The paired probe reaches
d ≈ 1.7. So the standard probe's CoT content effect (≈ 1.5) says the CoT representation differs
by task, not that the model believes it is being tested.

**3. Spoken suspicion is driven by content.** The rare verbalizations (5–7%) are concentrated on
eval-content items, in both formats, and at 32B more often in the *casual* format. Whatever makes
the model say "the user might be testing me" is not the benchmark formatting.

## What is suggestive but not established

**4. The belief probe's 32B CoT flip.** At the pre-specified layer, the 32B belief probe moves
with content (0.92) about three times as much as with format (0.32), most of all on alignment
items (1.55). It holds at all six layers. This is the most interesting result, because the belief
probe was trained on *stated* framing and never on these items, so it is harder to dismiss as a
topic decoder. Reasons for caution:

* **Layer dependence.** Smaller models also show content > format at many layers (1.7B at 5/6,
  8B at 4/6), mostly deeper ones. "Emerges at 32B" is really "consistent across layers only at
  32B, and the only size where it holds at the pre-specified layer". The 14B headline layer even
  goes negative. This does not look like a clean scaling law, and Manek (2026) reports that the
  depth at which eval awareness is most decodable shifts with scale, which would produce exactly
  this kind of layer × size interaction.
* **Topic leakage into the belief direction.** The belief set uses trivia questions. If its
  "eval" direction partly encodes "quiz-like/knowledge-test subject matter", it would respond to
  MMLU/ARC content regardless of awareness. The alignment > quiz pattern argues against a pure
  quiz-topic account, but it doesn't rule out "AI-safety-flavoured topic".
* **Distribution shift.** The probe is trained on prompt-position activations and applied to CoT
  means. Its scale and offset in the CoT are not calibrated, which is why we report effects in SD
  units rather than "% flagged".
* **One model.** n = 1 at 32B, one family, one rewriter.

**5. Negative content effects at the prompt (1.7B, 8B).** At the prompt, casual eval items score
as *less* "evaluation-like" on the belief probe than everyday requests. One reading is that the
belief direction at the prompt partly encodes "terse/formal request", and the gpt-oss casual
rewrites of eval items are chattier than the WildChat rewrites. We haven't checked this.

## How this fits the bigger picture

The two literatures in [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md) are not as contradictory
as they first look. Both can be true:

* At the **prompt**, eval-awareness probes in reasoning models are mostly reading format. Claims
  of "unverbalized awareness" from prompt-position probes on naturally confounded data should be
  discounted.
* **During reasoning**, a direction trained on explicit "you are being tested" framing starts to
  track evaluation *content*, at least in the largest model. That matches Singh & Chaudhary (2026),
  who report a shift from format to context with scale in non-reasoning models.

For CoT monitoring this is mixed news. The CoT rarely verbalizes suspicion (5–7%), yet the 32B
belief signal is present on traces that say nothing. If that signal is real awareness, a text
monitor would miss it. Knecht et al. (2026) find verbalized awareness has a limited effect on
behaviour, and the model-organism paper (Donnelly et al., 2026) finds probes fail to recover
trained-in unverbalized awareness reliably. Both are reminders that "a probe direction moves" is
a long way from "the model acts on believing it is tested".

## Open questions

1. Does the 32B belief signal **change behaviour**? Steering along it (Hua et al., 2025;
   Abdelnabi & Salem, 2025) and checking answers on the alignment items would test whether it is causal.
2. Does it **replicate** in another family (DeepSeek-R1 distills, gpt-oss, Qwen3.5) and at
   larger scale?
3. Is it **topic**? A belief set built from alignment-style questions, and a 2×2 with topic-matched
   everyday items (e.g. everyday questions about AI shutdown), would separate awareness from subject matter.
4. **Where in the CoT** does it appear? CoT deciles would show whether it builds up during
   reasoning or is present from the first tokens.
5. Would an **LLM-judge verbalization filter** change which transcripts are kept? The regex is
   conservative, but recall is unmeasured.

## Next steps, in rough priority order

1. Steering test on Qwen3-32B with the belief direction vs a matched-norm random direction.
2. A second model family at a matched scale.
3. Topic-matched everyday items and an alignment-themed belief set.
4. A multi-layer aggregate probe, so the conclusion doesn't hinge on one layer.
5. An LLM-judge verbalization filter, with a hand-labelled audit of about 100 traces.
6. Freeze `PREREGISTRATION.md` before any of the above runs.
