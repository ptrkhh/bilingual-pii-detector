# bilingual-pii-detector

Exact-span PII detection and redaction for English, Korean, and code-switched
text. A fine-tuned multilingual BERT tagger is combined with deterministic
checksum validators for the structured types, and the whole pipeline runs
offline: no network call is made at inference time.

Detects `PER`, `RRN`, `PHONE`, `EMAIL`, `ADDRESS`, `CARD`, and `ORG`, returning
zero-based end-exclusive Unicode code-point spans, the matched text, a
confidence score, and a redacted string.

Problem statement: [`PROBLEM.md`](PROBLEM.md). For a complete fresh-computer walkthrough, open [`GUIDE.html`](GUIDE.html).

## Quick start

Use Linux or WSL2 Ubuntu with an NVIDIA GPU. The training target is an RTX 3060
with at least 6 GB VRAM. CPU training is deliberately refused; CPU is used only
for the offline inference proof.

```bash
git clone git@github.com:ptrkhh/bilingual-pii-detector.git
cd bilingual-pii-detector
uv python install 3.11
uv sync --frozen
uv run pytest tests -q

# First run needs internet access for packages and the pinned Hugging Face model.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
PII_DEVICE=cuda PII_OUTPUT_DIR="$PWD" bash scripts/run_all.sh
```

The runner generates and validates data, trains seeds 17/29/43, calibrates
validation-only thresholds, builds the local bundle, evaluates the held-out
test split, proves CPU offline inference, and verifies the artifact.

Equivalent direct interpreter form:

```bash
.venv/bin/python -m bilingual_pii.cli validate --config configs/default.json
```

`uv` owns `uv.lock` and `.venv/`; `.venv/bin/python` is the explicit
interpreter for scripts that need one.

## Reproduction contract

- Base model: `google-bert/bert-base-multilingual-cased`
- Model revision: `3f076fdb1ab68d5b2880cb87a0886f315b8146f8`
- Types: `PER`, `RRN`, `PHONE`, `EMAIL`, `ADDRESS`, `CARD`, `ORG`
- Unicode offsets: NFC text, Python code-point indices, end-exclusive spans
- Labels: full 15-label BIO scheme
- Tokenization: max length 256, stride 64
- Data: 90,000 synthetic rows; 72,000 train, 9,000 validation, 9,000 test
- Languages: each split has 3,000/24,000 rows per `en`, `ko`, and `mixed`
- Training: seeds 17, 29, 43; physical batch 2; accumulation 16; FP16;
  gradient checkpointing; early stopping
- Selection: validation exact-span macro-F1, then training epoch loss and seed
- Value formats: emails use the reserved `example.com`; English phones use the
  North American `+1 NPA-555-XXXX` form and Korean phones `010-XXXX-XXXX`; RRNs
  and cards carry valid check digits
- Rules: validated RRN, phone, email, and card candidates, each covering 100% of
  the corpus values of its type; thresholds are selected on validation only with
  F2 and a 0.90 precision floor, scored through the same filter that serves
  predictions
- Redaction: accepted spans are applied from right to left

## Verified result from this run

- Selected checkpoint: seed 17, epoch 4
- Validation macro-F1: `1.0000000000`
- Held-out hybrid exact-span F1: `0.9997155`
- Held-out hybrid precision/recall: `0.9996586` / `0.9997724`
- Tagger-only F1: `0.9780332`
- Rules-only F1: `0.5160882` (precision `1.0000000`, recall `0.3477890`, which is
  every structured span in the split)
- Test records: 9,000; 17,571 gold spans, 17,573 predicted
- Test data SHA-256: `04e713b516ebd95ab7081cd720f265cecde392901f040b4c830ba46ed692fa93`
- Bundle SHA-256: `02405aaca0c62c3a51e51bca85b2f1b2932fa1149c57addb807d49dfcb016b08`
- Peak VRAM 957 MB; 85.4 s to score 9,000 records on the RTX 3060
- Tests: 62 passed

### How much this number means

**The benchmark is saturated, so treat `0.9997` as a floor on this corpus, not
as a capability estimate.** Validation macro-F1 reached exactly `1.0` for two of
three seeds, every calibrated threshold landed on the grid minimum `0.10` with
perfect validation precision and recall, and the whole test split contains six
span errors. A saturated benchmark cannot rank checkpoints, so cross-seed
selection fell through to the training-loss tie-break, which is not a
generalisation signal.

Behaviour on text outside the templates is the more informative measure. The
model transfers well to unseen real formats — `(415) 555-0132`,
`+44 20 7946 0958`, `john.obrien@acme.co.uk`, `서울특별시 강남구 테헤란로 152`,
and Korean names it has never seen are all recovered exactly. It also fails in
ways this corpus cannot show:

- `이번 계약은 LG화학과 체결했고` splits `LG화학` into `LG` as `PER` and
  `화학과` as `ORG`. Korean company names without a space are mis-segmented.
- `order ORD-99 shipped 2026-03-04` redacts the date as `PHONE` with score
  `1.000` and the order ID as `ORG`, on a sentence containing no PII.

The second case is the sharper one: validators are **additive only**. They can
contribute a span or win an overlap, but nothing lets a validator veto a
confident model span, so a date the phone rule rejects is still emitted as
`PHONE`. See `docs/design.md` for the recorded limitations.

## Important paths

- [`GUIDE.html`](GUIDE.html): fresh-computer setup and recovery guide
- [`docs/design.md`](docs/design.md): architecture, contracts, and known limitations
- [`configs/default.json`](configs/default.json): pinned experiment contract
- [`scripts/run_all.sh`](scripts/run_all.sh): end-to-end runner
- [`src/bilingual_pii/`](src/bilingual_pii/): implementation and CLI
- [`data/processed/`](data/processed/): generated JSONL splits
- [`artifacts/runs/`](artifacts/runs/): seed manifests/checkpoints
- [`artifacts/model/`](artifacts/model/): self-contained local bundle
- [`artifacts/thresholds.json`](artifacts/thresholds.json): frozen thresholds
- [`reports/metrics.md`](reports/metrics.md): test metrics and ablations
- [`reports/offline_prediction.json`](reports/offline_prediction.json): CPU proof
- [`STATUS.md`](STATUS.md): execution status and evidence
- [`docs/data_card.md`](docs/data_card.md): data provenance and limits

## Direct commands

```bash
# Validate generated data.
uv run python -m bilingual_pii.cli validate --config configs/default.json

# Train one seed on CUDA.
uv run python -m bilingual_pii.cli train --config configs/default.json --seed 17

# Calibrate, bundle, and evaluate after all three seeds finish.
uv run python -m bilingual_pii.cli calibrate --config configs/default.json \
  --split validation --device cuda --output artifacts/thresholds.json
uv run python -m bilingual_pii.cli bundle --config configs/default.json \
  --thresholds artifacts/thresholds.json --output artifacts/model
uv run python -m bilingual_pii.cli evaluate --config configs/default.json \
  --split test --device cuda --model artifacts/model \
  --thresholds artifacts/thresholds.json --output reports/metrics.json
uv run python -m bilingual_pii.cli verify-artifact --model artifacts/model

# Offline CPU proof after the bundle exists.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python -m bilingual_pii.cli predict \
  --model artifacts/model --device cpu \
  --text "Please email 김민준 at minjun@example.com."
```

If a run is interrupted, rerun the runner. Completed seed manifests are reused;
an interrupted seed without a completed manifest may restart. Keep
`artifacts/runs/` intact.
