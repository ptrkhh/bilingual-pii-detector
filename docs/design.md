# Design

## Scope

A self-contained, local-only bilingual PII token-classification project. Source,
tests, dataset generator, reports, model artifacts, and the lock file all live in
this repository, and nothing reaches the network at inference time.

The system supports exactly `PER`, `RRN`, `PHONE`, `EMAIL`, `ADDRESS`, `CARD`,
and `ORG`. It returns zero-based, Python Unicode code-point spans with an
end-exclusive boundary, the original entity text, a confidence score, and a
redacted string.

## Architecture

The pipeline has five small boundaries:

1. `schema.py` owns the canonical JSONL record and rejects invalid bounds,
   mismatched substrings, overlap, unsorted entities, duplicate spans, and
   unsupported types.
2. `generate.py` creates deterministic NFC synthetic English, Korean, and
   true code-switched records. Template families and value pools are assigned
   to splits before rows are generated, preventing leakage.
3. `tokenize_data.py` converts character spans to BIO labels using the pinned
   fast tokenizer offset mapping and retains record/window provenance.
4. `train.py` fine-tunes pinned `google-bert/bert-base-multilingual-cased`
   with the GPU path selected for the available RTX 3060. FP16,
   gradient-checkpointing, physical batch size 2, and accumulation 16 preserve
   the intended effective batch while controlling 6 GB VRAM use. Training
   fails if CUDA is unavailable rather than silently switching to CPU.
5. `infer.py`, `rules.py`, `metrics.py`, and `evaluate.py` decode model
   windows, validate structured candidates, merge non-overlapping spans,
   freeze validation-selected thresholds, redact right-to-left, and report
   exact-span results by language and type.

`cli.py` is the only user-facing entry point. `run_all.sh` invokes the CLI in
the required order and accepts `PII_DEVICE` and `PII_OUTPUT_DIR`.

## Data flow

```text
templates + Faker + safe generators
    -> canonical JSONL splits
    -> schema validation and leakage checks
    -> fast-tokenizer BIO windows
    -> GPU fine-tuning for seeds 17, 29, 43
    -> validation checkpoint selection
    -> validation threshold calibration
    -> frozen test evaluation
    -> offline model bundle + reports + one-line prediction
```

The model is the primary detector. Deterministic validators contribute
high-precision `RRN`, `PHONE`, `EMAIL`, and `CARD` candidates and win overlap
resolution against model spans. Reports contain tagger-only, rules-only, and
hybrid ablations so the hybrid behavior is not presented as model-only
performance.

Validators are **additive only**. A validated span can be added or can displace
an overlapping model span, but no validator can veto a confident model span that
it would itself reject. A date such as `2026-03-04` that the phone rule declines
is therefore still emitted as `PHONE` if the tagger asserts it. Making the four
validated types reject unvalidated model spans is a plausible extension, but it
trades recall on formats the regexes do not cover and is not part of this
contract.

## Exact-span and redaction contract

Inference never normalizes input before calculating or returning offsets. A
prediction is valid only when `text[start:end] == prediction.text`. Candidate
spans are trimmed only for whitespace outside the predicted group; punctuation
is retained unless the validator explicitly excludes trailing punctuation.

Duplicate window predictions aggregate by mean log probability. Orphan
`I-TYPE` labels start a new entity and increment a logged counter. Overlap
resolution is deterministic: validated structured candidates, higher score,
longer span, then lexical type order. Redactions apply from the highest start
offset to the lowest, replacing accepted spans with `[TYPE]`.

Thresholds are searched only on validation data from `0.10` through `0.95` in
`0.05` increments. Each type maximizes exact-span F2 while requiring at least
`0.90` precision when possible; otherwise its highest-F2 threshold and the
shortfall are reported. The selected file records data and checkpoint hashes
before test data is opened.

Each grid point is scored through `filter_candidates`, the same function that
serves predictions, so a calibrated threshold describes the spans inference
will actually emit. Scoring a differently merged candidate set would let
calibration and serving disagree: a validated rule span bypasses thresholds at
serving time, and a calibration pass that instead averaged its score with an
overlapping low-confidence model span would predict a drop that never happens.

Checkpoint selection is validation exact-span macro-F1, then the training epoch
loss of the selected epoch, then the seed. The manifest field is named
`train_epoch_loss` because that is what it holds; the run does not compute a
separate validation loss.

## Reproducibility and offline behavior

- Python 3.11 is managed by `uv`; `uv.lock` pins resolved dependencies.
- Data seed is `20260820`; training seeds are `17`, `29`, and `43`.
- The model revision is pinned to
  `3f076fdb1ab68d5b2880cb87a0886f315b8146f8`.
- Manifests record package versions, CUDA/GPU details, model revision, data
  hashes, hyperparameters, seed, duration, and validation metrics. Checkpoint
  paths are stored relative to the artifacts directory, so a project that is
  moved or copied still resolves and reuses its completed runs.
- The final bundle contains model weights, tokenizer files, labels,
  thresholds, and manifest. Runtime Hub access is forbidden.
- CPU inference is retained as an offline proof; CPU-only training is not a
  supported fallback for this run.

## Failure handling

The runner stops on failed validation, leakage, missing artifacts, missing
CUDA, or failed tests. A GPU out-of-memory error may be retried first with
physical batch size 1 and accumulation 32. After three failures of the same
blocker, the exact error is recorded in `STATUS.md` and that task
stops, as required by the execution plan.

No real customer or production PII is read, contacted, or included. Generated
values are treated as potentially coincidental. Audit corrections are made in
generators/templates and followed by full regeneration, never by editing
processed JSONL rows.

## Verification strategy

Tests are written before each behavior implementation. The smallest useful
checks cover Unicode offsets, schema invariants, deterministic generation and
split isolation, BIO alignment, strict exact-span metrics, checksum validators,
window merging, threshold/redaction determinism, CLI artifact/report shape,
and offline prediction. Full verification runs the complete pytest suite,
artifact verification, data validation, and the one-command runner where
resources permit.

## Known limitations of this run

- **Validation is saturated.** Two of three seeds reach exactly `1.0` validation
  macro-F1 and every calibrated threshold lands on the grid minimum `0.10` with
  perfect validation precision and recall. The selection metric and the
  threshold search therefore have nothing left to discriminate.
- **Cross-seed selection is not a generalisation signal.** With seeds tied at
  the ceiling, `select_checkpoint` resolves on training epoch loss. Within a
  seed the guard still works: seed 29 kept epoch 3 over epoch 4 because epoch 4
  regressed on validation F1. Computing a real per-epoch validation loss for the
  tie-break is the principled fix and requires a retrain to take effect.
- **Validators cannot reject.** See the additive-only note above.
- **Korean compound organisation names split.** `LG화학` is segmented into `LG`
  and `화학과` rather than held together.
- **`padding="max_length"` pads every short record to 256 tokens.** Dynamic
  padding is mathematically equivalent here because padded positions carry
  `-100` labels and a zero attention mask, so this is available as a pure
  speedup that would change no result.

## Explicit non-goals

- No web service, UI, external inference API, prompted LLM, or production data.
- No performance claims on any data outside the generated corpus.
- No external annotated corpus dependency for the core run; any additional
  `PER`/`ORG` augmentation would be reported separately.

