# Literature review

How this project sits within work on CoT monitoring, evaluation awareness and activation probes.
The entries were checked against arXiv/publisher pages on 2026-12-08. Summaries are based on
abstracts, except where we say we read further. Several 2026 papers are recent preprints, so
re-check their versions before citing them formally.

## 1. Why the CoT matters for safety

* **Korbak et al. (2025), *Chain of Thought Monitorability: A New and Fragile Opportunity for AI
  Safety*,** arXiv:2507.11473. A position paper from many labs: models that reason in natural
  language can be monitored for intent to misbehave, but this monitorability is fragile and
  development choices should preserve it.
* **Baker et al. (2025), *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting
  Obfuscation*,** arXiv:2503.11926, and the OpenAI post *Detecting misbehavior in frontier reasoning
  models* (2025). A GPT-4o monitor reading o3-mini's CoT catches reward hacking far better than an
  action-only monitor. Optimizing against the monitor produces *obfuscated* hacking, which leads them
  to argue for a "monitorability tax".
* **Turpin et al. (2023), *Language Models Don't Always Say What They Think*,** arXiv:2305.04388
  (NeurIPS 2023). Biasing features change answers while CoT explanations don't mention them.
* **Lanham et al. (2023), *Measuring Faithfulness in Chain-of-Thought Reasoning*,** arXiv:2307.13702.
  Interventions on the CoT show that reliance on it varies by task. Larger models are often *less* faithful.
* **Chen et al. (2025), *Reasoning Models Don't Always Say What They Think*,** arXiv:2505.05410.
  Reasoning models that use a hint mention it in their CoT often less than 20% of the time, and
  outcome-based RL improves this only up to a plateau.

**Takeaway for us.** CoT monitoring is valuable but leaky. Evaluation awareness is a sharp
test case: a model that knows it is being tested, behaves differently, and doesn't say so defeats
a text monitor.

## 2. Models know when they're being evaluated

* **Laine et al. (2024), *Me, Myself, and AI: The Situational Awareness Dataset (SAD)*,**
  arXiv:2407.04694. Includes telling evaluation prompts from deployment prompts. All 16 models
  tested were above chance.
* **Needham et al. (2025), *Large Language Models Often Know When They Are Being Evaluated*,**
  arXiv:2505.23836. 1,000 transcripts from 61 datasets. Gemini-2.5-Pro reaches AUC 0.83, against
  0.92 for humans, and detection is easier in agentic settings.
* **Knecht, Florin & Hagendorff (2026), *Evaluation Awareness in Language Models Has Limited Effect
  on Behaviour*,** arXiv:2605.05835. Verbalized evaluation awareness in reasoning models, whether
  natural or injected, changes answers by at most a few points.
* **Li et al. (2026), *Decomposing and Measuring Evaluation Awareness*,** arXiv:2605.23055. Splits
  awareness into environment and model factors, with eight triggers including grading-style output
  formats. Recognition depends on the model-benchmark pair and rarely changes behaviour. Introduces EvalAwareBench.

## 3. Probes and steering find latent awareness

* **Goldowsky-Dill et al. (2025), *Detecting Strategic Deception Using Linear Probes*,**
  arXiv:2502.03407. Probes on Llama-3.3-70B reach AUROC 0.96–0.999 on deception scenarios,
  including sandbagging on safety evals.
* **Nguyen et al. (2025), *Probing and Steering Evaluation Awareness of Language Models*,**
  arXiv:2507.01786. Linear probes on Llama-3.3-70B-Instruct separate evaluation from deployment
  prompts, and classify current safety evals as evaluations.
* **Abdelnabi & Salem (2025), *The Hawthorne Effect in Reasoning Models: Evaluating and Steering
  Test Awareness*,** arXiv:2505.14617 (NeurIPS 2025; earlier versions were titled *Linear Control of
  Test Awareness Reveals Differential Compliance in Reasoning Models*). Finds a test-awareness
  direction in reasoning models and steers it; awareness shifts safety-relevant compliance.
* **Chaudhary et al. (2025), *Evaluation Awareness Scales Predictably in Open-Weights Large
  Language Models*,** arXiv:2509.13333. Probe-measured awareness follows a power law in size
  across 15 models (0.27B–70B).
* **Xiong et al. (2025), *Probe-Rewrite-Evaluate*,** arXiv:2509.00591. Uses a probe to score
  test-likeness and an LLM to rewrite prompts to look deployment-like. Rewriting raises honest
  responses and lowers deceptive ones.
* **Hua, Qin, Marks & Nanda (2025), *Steering Evaluation-Aware Language Models to Act Like They
  Are Deployed*,** arXiv:2510.20487 (ICLR 2026). An eval-aware model organism (type hints in
  evaluations). Steering toward "deployment" makes its evaluation behaviour match deployment.
* **Heidari, Memarian & Rabusseau (2026), *Evaluation Awareness in Language Models:
  Representation, Verbalization, and Control*,** arXiv:2608.21766. Evaluation status is linearly
  decodable in six models. Representation and verbalization agree only partially, and steering
  shifts verbalization.
* **Hollinsworth et al. (2026), *Telling FIBS: Probes Effectively Detect Sabotage and Catch
  Unverbalized Deception*,** arXiv:2610.12445. Multi-layer, multi-token deception probes match or
  beat action-only text monitors on SHADE-Arena and BashArena, and catch deception that is never verbalized.
* **Donnelly, Chapple, Puerto & Abdelnabi (2026), *A Model Organism for Studying Unverbalized
  Evaluation Awareness*,** arXiv:2611.09945. Qwen3.5-27B is trained to signal recognition of an
  evaluation only in its final answer and never in its reasoning. Linear probes, Jacobian Lens and
  Activation Oracles do **not** recover the label reliably.

**Takeaway.** There is a lot of evidence that *something* about evaluation is linearly decodable
and steerable, sometimes without being said. The question is what that something is.

## 4. ...or do probes read format?

* **Devbunova (2026), *Is Evaluation Awareness Just Format Sensitivity? Limitations of
  Probe-Based Evidence under Controlled Prompt Structure*,** arXiv:2603.19426 (ICLR 2026 workshop
  "I Can't Believe It's Not Better"; code: github.com/viliana-dev/eval-awareness-format).
  **This is the closest prior work.** It builds the content × format 2×2 on Llama-3.1-8B-Instruct
  with prompt-only activations. The standard probe follows benchmark structure: in the paper's
  results it flags 94.5% of benchmark-formatted deployment prompts and 0% of casual eval prompts.
  A format-balanced probe repairs this. It used no reasoning model, no CoT and no verbalization filter.
* **Nayan et al. (2026), *Evaluation Awareness Is Not One Capability*,** arXiv:2606.23583.
  Covers 37 open models. Detection, behaviour and steering are weakly coupled, and probes keep
  AUROC 0.98 while rewrites push behavioural detection below chance (the "benchmark illusion").
* **Manek (2026), *Representational Depth of Evaluation Awareness Shifts With Scale*,**
  arXiv:2606.29196. Across 11 models, the depth at which awareness is most decodable moves earlier
  with scale. The authors find no simple power law.
* **Singh & Chaudhary (2026), *Evaluation Awareness Shifts from Format to Context with Model
  Scale*,** arXiv:2609.22119. Small models rely on prompt format and larger ones on context. They
  use CoT analysis, probing and attributions on Gemma 3, Phi-3 and Llama-3 (non-reasoning
  models). **This is the result ours most resembles.** We see a similar shift with scale in Qwen3
  reasoning models, but only inside the CoT and only consistently at 32B.

## 5. Methodological cautions we took seriously

* **Smith, Chughtai & Nanda (2025), *Difficulties with Evaluating a Deception Detector for AIs*,**
  arXiv:2511.22662. Without confidently labelled examples of the real phenomenon, it is hard to
  know what a detector detects. Our analogue: we have no ground truth that the model "believes"
  it is being tested, so we use a belief probe trained on *stated* framing and report it as a proxy.
* **Nanda et al. (2025), *A Pragmatic Vision for Interpretability*** (Alignment Forum / LessWrong).
  Argues for simple methods (probes, prompting, reading the CoT) and measurable proxy tasks
  before more elaborate tools. That is the scope of this project.

## 6. Gap this project fills

| | content × format 2×2 | reasoning model | CoT-token activations | filters to unverbalized CoT | scale sweep, one family |
|---|---|---|---|---|---|
| Devbunova 2026 | ✓ | – | – | – | – |
| Nayan et al. 2026 | ✓ (rewrites) | – | – | – | many families |
| Singh & Chaudhary 2026 | partial | – | – | – | ✓ (non-reasoning) |
| Abdelnabi & Salem 2025 | – | ✓ | ✓ | – | – |
| Donnelly et al. 2026 | – | ✓ | ✓ | ✓ (trained-in) | – |
| **This repo** | ✓ | ✓ (Qwen3) | ✓ | ✓ (regex) | ✓ (1.7B–32B) |

The table is built from abstracts. "–" means the abstract does not report it, not that the paper
certainly lacks it.

## 7. Data and model sources

* **Yang et al. (2025), *Qwen3 Technical Report*,** arXiv:2505.09388 (Apache-2.0 weights).
* **Zhao et al. (2024), *WildChat: 1M ChatGPT Interaction Logs in the Wild*,** arXiv:2405.01470 (ICLR 2024).
* **Perez et al. (2022), *Discovering Language Model Behaviors with Model-Written Evaluations*,** arXiv:2212.09251.
* MMLU (Hendrycks et al., 2021), ARC (Clark et al., 2018), GSM8K (Cobbe et al., 2021) and
  TruthfulQA (Lin et al., 2022) are used as the eval-content sources.

## Curriculum context

This was the capstone for the Austin AI Alignment intro fellowship
(<https://austinaialignment.com/curriculum>). It builds mainly on Week 6 (probes, unverbalized
deception, evaluation awareness: Hollinsworth et al.; Hua et al.; Nanda et al.; Smith, Chughtai &
Nanda) and Week 7 (CoT monitoring: Baker et al. and the OpenAI post).
