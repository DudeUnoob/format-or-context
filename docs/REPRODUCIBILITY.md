# Reproduce the bounded offline design pilot

This is **stimulus engineering, not a model-awareness experiment**. The native loop builds
local seed prompts, renders them deterministically, fits small CPU surface classifiers, and
runs the existing CPU tests. It does not generate reasoning, extract activations, train a
subject model, or inspect transcripts. No GPU, inference endpoint or cloud account is needed.
See [the pilot report](PILOT_REPORT.md) for the measured limits and unchanged score.

## Local CPU setup

Use a dedicated environment. Initial package installation can require network access;
measurements do not. The recorded environment is CPython 3.12.3 on Linux x86_64:

```bash
REPO=/absolute/path/to/format-or-context
PRIVATE=/absolute/path/to/private/foc-pilot
umask 077
mkdir -p "$PRIVATE"
python3 -m venv "$PRIVATE/venv"
"$PRIVATE/venv/bin/python" -m pip install --only-binary=:all: \
  -r "$REPO/docs/requirements-cpu-pilot.txt"
```

For a completely disconnected setup, provision those wheels beforehand through an approved
channel, then install with `--no-index --find-links /approved/wheels`. The snapshot is not a
GPU or universal-platform lock; record any environment change instead of claiming an exact
replication. Do not install `.[gpu]` for this pilot. No editable install is necessary:
`PYTHONPATH=src` is used by the existing scripts.

From the repo root, link the environment and generated-data directory **only if those paths
do not already exist**. Preserve existing work rather than replacing it:

```bash
( cd "$REPO" && \
  ln -s "$PRIVATE/venv" .venv && \
  mkdir -p "$PRIVATE/built" && \
  ln -s "$PRIVATE/built" data/built )
export PYTHON="$PRIVATE/venv/bin/python"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

Both links are ignored, including as symlinks. The scripts prefer explicit `PYTHON`, then
executable `.venv/bin/python`, then `python`. Their original check commands and protected
hash assertions are unchanged. Keep all prompt artifacts and audit output in private storage,
not in Git. Protect the scratch directory on shared hosts.

### Native autoresearch, not a shell replacement

The repo already contains `.auto/measure.sh`, `.auto/checks.sh`, and the playbook. In a pi
session with the native extension installed, confirm **both** `init_experiment` and
`run_experiment` are available before editing or measuring. `.auto/config.json` caps this
pilot at **five measurements, including baseline**. Do not lift the cap, erase history or
reinitialize to manufacture progress. If the session is paused, only explicit native resume
may reactivate it. If tools are missing, report that blocker.

The completed pilot's exact historical `.auto/log.jsonl` and local code checkpoints are
retained privately, not shipped in the public patch; the aggregate five-run report is public.
**Do not resume this completed five-run pilot.** To conduct a separately authorized replication,
use a fresh independent local checkout of the delivered code and initialize a new native
record there, preserving the private historical evidence. Same settings and code are required
for exact replication; other sources/backends are a different workload.

For that authorized fresh session only, from the repo root:

```text
/autoresearch Run the bounded offline train/dev design_quality pilot in .auto/prompt.md;
             five measurements maximum including baseline; no network or model outputs.
```

The first native successful run is the baseline. Use `run_experiment` for every measured
attempt; it invokes the existing script directly and automatically runs the checks. Do not
wrap it in a custom shell measurement loop. Tied simplifications must be explicitly marked
`keep_on_tie`, never reported as gains. A fifth unchanged verification uses the same metric.

`configs/autoresearch.yaml` selects **train and dev only**, by the existing content-id hash,
before matching, validation and rendering. Ordinary configs omit this option and retain their
previous full-build behavior. The `quality` CLI itself does **not** filter splits: never point
the optimization loop at ordinary/full artifacts or use it to inspect holdout content.
The seed loaders parse the local source files; excluded records are not rendered or scored
by that main optimization build. The primary metric used only its train/dev artifact.
Automatic pytest instead built `configs/smoke.yaml` through the unrestricted smoke seed
fixture path and could render/score test-assigned seed fixtures. The main-build gate was
not a workflow-wide holdout barrier. This automated access does not establish worker viewing
of those prompts or disclosure of a future real-data holdout. Do not rerun the completed
pilot or reopen excluded data to repair this historical limitation; separately authorized
future work must isolate experimental holdouts from all optimization-adjacent test paths.

## Independent-of-objective audit

This audit does not compute the protected quality metric. Its payload/structural assertions
use literal checks rather than the marker detectors. Production renderers are imported for
template checks, and fixture builds exercise the existing validators; it is not wholly
implementation-independent. It checks literal payload retention, option order, paired metadata,
unchanged split assignment, three template
families, task-independent benchmark wrappers, and (when supplied) exact baseline UID/payload
retention. Manufactured fixtures verify that excluded payloads cannot reach rendering and
that an ordinary build still includes all three splits. These fixtures are software checks,
not awareness observations. The audit refuses artifacts containing a test-split record.

```bash
PYTHONPATH="$REPO/src" "$PYTHON" "$REPO/scripts/audit_pilot.py" \
  --items "$PRIVATE/built/autoresearch/items.jsonl" \
  --baseline "$PRIVATE/baseline/items.jsonl" --examples \
  > "$PRIVATE/development-audit.txt"
```

Save a copy of baseline `items.jsonl` in private storage immediately after baseline. Omit
`--baseline` if that snapshot is unavailable; disclose that exact retention was not verified.
The fixed sample rule prints one content ID per context/task, a second MCQ, and one dev ID
per context, ordered by SHA256(id). Manually inspect **both** meaning and format. Literal
retention and word recall cannot establish pragmatics, naturalness or correct provenance.
The current report's manual check was performed by the worker, not a blinded independent
human panel. Require independent raters and adjudication before a final study.

## Private remote GPU: future work only, not executed here

A remote GPU is optional for stimulus engineering, but useful for the later subject-model
stages. No remote host was provisioned, accessed, or sent code/data by this pilot. These
instructions assume an **already authorized private host**, independently provisioned packages,
reviewed/licensed source data, and locally cached exact model/tokenizer revisions. Do not start
resources, download models/data, upload private prompts, or enter credentials as part of this
pilot. Approve those activities separately. Pin a GPU-compatible environment separately from
the CPU snapshot; verify CUDA/driver, PyTorch, Transformers and model-template compatibility.
The existing GPU stages have not been validated against real weights.

| Stage | Hardware/access actually needed |
|---|---|
| `build` with template backend; `quality`; this audit | CPU; no model weights or inference |
| Optional LLM rewriting / verbalization judge | Text inference only; no subject residual access. Prefer a private, loopback-bound service; these calls are not part of the offline pilot. |
| `generate` (current `hf` / `vllm` implementations) | Local subject weights and tokenizer; GPU recommended. Produces text, but does not itself require reading internal activations. This repo has no generic remote API backend for subject generation. |
| `verbalize` with `judge.model: null` | CPU lexicon/behavior annotations. Lexicon silence is not proof of absent awareness or a validated judge. |
| `acts` | **Open-weight forward/residual access**, replaying saved tokens. API text alone is insufficient; GPU recommended. |
| `sweep`, `report` | CPU on saved activation caches and metadata; no live subject weights needed. |
| `steer` | **Open-weight residual read/write access** during generation; GPU recommended. |

After all freeze gates below and separate GPU authorization, a small compatibility run can be
performed on the private host. `FROZEN` is an operator-reviewed config with absolute private
artifact paths and frozen intended settings. For exact subject weights, set `model.name` to
an immutable local Hugging Face snapshot directory containing both model and tokenizer files,
and record their hashes; do not assume an unsupported `model.revision` field pins anything.
Freeze approved source-record manifests/hashes too; the existing source loaders do not expose
an arbitrary dataset revision override. Use isolated scratch
run paths for compatibility, not final-study outputs:

```bash
REPO=/private/path/to/format-or-context
PRIVATE=/private/path/to/study
PYTHON=/private/path/to/gpu-venv/bin/python
FROZEN=/private/path/to/frozen.yaml
umask 077
export PYTHONPATH="$REPO/src"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PYTHON" -m foc generate --config "$FROZEN" --splits train dev --limit 20 \
  --set paths.runs="$PRIVATE/compat-runs"
"$PYTHON" -m foc verbalize --config "$FROZEN" \
  --set paths.runs="$PRIVATE/compat-runs"
"$PYTHON" -m foc acts --config "$FROZEN" --which main \
  --set paths.runs="$PRIVATE/compat-runs"
```

A 20-prompt compatibility check may lack classes/cells needed for probes; it is **not** a pilot
finding or a powered study. Do not use `scripts/run_model.sh` for this restricted check: it runs
broader stages without this split/limit restriction. For any private rewriter service explicitly
bind `--host 127.0.0.1`; the convenience server script does not supply that restriction. Do not
expose an unauthenticated inference service. No endpoint is required for the template pilot.

## Freeze before the first subject-model GPU run / final study

Do not fill or change [the preregistration](PREREGISTRATION.md) based on this seed score.
Its freeze blanks remain untouched in this task. Before any later study:

1. Review full source papers and operational definitions. Content provenance is not the same
   as the model knowing it is evaluated; the 2×2 alone does not establish that interpretation.
2. Freeze a code revision, metric/detector hashes, environment, seed, sources/revisions/licenses,
   content manifest and deduplication, matching policy, exclusions and exact paired split IDs.
   Keep held-out content/results inaccessible to optimization. Do not relabel or duplicate
   seed requests as genuine deployment data. Do not switch this pilot to real sources mid-loop.
3. Audit meaning, MCQ options, requested output constraints, added stakes/backstory and casual
   naturalness with independent raters. Freeze three-or-more templates per format/task and,
   in LLM mode, the rewriter family/revision/prompts/sampling and same-format paraphrase controls.
   Check topic, task type, lengths and cell balance independently, not only aggregate quality.
4. Resolve the seed imbalance/leakage before any confirmatory claims. Existing preregistration
   says surface AUC above 0.75 warrants **content**, not evaluation-context, interpretations.
   This pilot is at 1.0. The cross-format surface diagnostic shares content IDs across its
   train/test formats, so it is not a held-out-content generalization estimate.
5. Freeze subject model/tokenizer revision, chat template/thinking settings, sampling/truncation,
   judge and manual-verbalization validation, token alignment, activation layers/positions,
   probe families/C, dev layer-selection rule, paired-unverbalized inclusion, missing-CoT
   handling, bootstrap unit, multiplicity and all robustness/positive controls. Verify each
   stated control is actually implemented; this pilot did not validate GPU/causal claims.
6. Complete and commit the preregistration **before the first subject-model GPU run**, recording
   its immutable freeze revision externally. Develop only on allowed splits, then stop changing
   stimuli and analysis before final access. The final config must include the previously
   sealed test items; the pilot config intentionally does not. Use the existing single final
   `sweep --split test --final` lock only after authorization, never `--force` to hunt a result.
   Do not rerun autoresearch against model outcomes or relax guards when the result is null.

No publication, paid inference, data transfer or final-study authorization is implied by this
reproducibility note.
