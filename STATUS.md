# Project status

## Environment

- Hardware and runtime evidence is recorded below.
- Training resource decision: RTX 3060 GPU required; CPU-only training is not accepted.
- Data scope: synthetic values only; no private or production PII source is in scope.

## Completed

- Design approved and recorded in `docs/design.md`.
- Python 3.11.15 installed by `uv`; dependency lock resolved 54 packages.
- CUDA-enabled environment imports `torch==2.13.0+cu130`, `transformers==4.57.6`, and `faker==37.12.0`.
- CUDA check: `True`; device: `NVIDIA GeForce RTX 3060 Laptop GPU`.
- Generated and validated the 90,000-row synthetic corpus: 72,000 train,
  9,000 validation, and 9,000 test; each split is balanced 1:1:1 across
  English/Korean/mixed and has zero reported violations.
- Dataset hashes: train
  `7d1a697826eea0e40c4ef2ce022eaacbb16812a8acd8be18e079d65aab91f7cb`,
  validation
  `b476094a93a0c947ccb07538cf319f83f74c8f4f3234af01cc83b5ce22e091fc`,
  test
  `04e713b516ebd95ab7081cd720f265cecde392901f040b4c830ba46ed692fa93`.
- The 90-record audit export is present at `reports/data_audit.jsonl`.
- Schema, generator, alignment, metrics, training-config, rules, inference,
  and evaluation tests pass: `.venv/bin/pytest tests -q` => 62 passed.
- Smoke training (`train --smoke-test`) completed on the RTX 3060 and confirmed
  the pinned model loads from the local cache and uses CUDA. Its throwaway
  checkpoint has since been removed; rerun the flag to reproduce it.
- Full GPU training completed for seeds 17, 29, and 43 with physical batch 2,
  gradient accumulation 16, FP16, and gradient checkpointing. Selected
  checkpoints are seed 17 epoch 4 (`1.0` validation macro-F1), seed 29 epoch 3
  (`1.0`), and seed 43 epoch 1 (`0.9971831387`). With seeds 17 and 29 tied at
  the ceiling the selector resolved on training epoch loss and chose seed 17
  epoch 4.
- Validation-only calibrated thresholds are present at
  `artifacts/thresholds.json`. Every type met the 0.90 precision floor,
  and every type selected the grid minimum `0.10` at precision and recall `1.0`,
  so the calibration is saturated rather than discriminating.
- The self-contained bundle is present at `artifacts/model` and passed
  local-files-only verification (`ok: true`, 177,274,383 parameters), including
  the label-contract check against the decoder.
- Held-out test evaluation is present at `reports/metrics.json` and
  `reports/metrics.md`: hybrid exact-span F1 `0.9997155`, precision
  `0.9996586`, recall `0.9997724`; tagger-only `0.9780332`; rules-only
  `0.5160882` at precision `1.0` and recall `0.3477890`, which is every
  structured span in the split.
- CPU offline inference proof is present at
  `reports/offline_prediction.json`; it detected Korean `PER` and
  `EMAIL`, redacted both, and reported `network: not used; local_files_only=true`.
- Final artifact verification JSON is saved at `reports/final_verify.json`;
  its computed bundle hash is
  `02405aaca0c62c3a51e51bca85b2f1b2932fa1149c57addb807d49dfcb016b08`.
- The full `scripts/run_all.sh` gate completed with exit code 0.
- Fresh-machine replication instructions are present in `GUIDE.html`
  and the short entry point is `README.md`.
- CLI includes `generate`, `validate`, `audit`, `train`, `calibrate`,
  `bundle`, `evaluate`, `verify-artifact`, and `predict`; the runner is
  `scripts/run_all.sh`.

## Current

- Implementation and verification are complete.
- A turn-based review on 2026-08-24/25 found and fixed three high-severity
  defects, five medium, and two low. All were reproduced mechanically before
  being accepted. The corpus was regenerated and all three seeds retrained
  because one fix changed generated values.

  | Severity | Defect | Evidence |
  |---|---|---|
  | HIGH | `EMAIL` validator missed any address ending a sentence or followed by Hangul, because its trailing guard used Unicode `\w` | 8,500 of 16,320 train emails missed; rule recall `0.4792` -> `1.0000` |
  | HIGH | `CARD` validator relabelled checksum-failing Korean RRNs as payment cards | every CARD false positive in the prior run (21 validation, 21 test); rules precision `0.9963` -> `1.0000` |
  | HIGH | English `PHONE` values used an invalid 4-digit exchange the US rule could never match | `en` rule recall `0/381`; now `381/381` |
  | MED | Calibration scored a different candidate set than inference served | at threshold `0.9` calibration predicted `[]` where serving emitted the span |
  | MED | Manifest `validation_loss` held the training epoch loss | renamed `train_epoch_loss`; selector and docs corrected |
  | MED | Absolute checkpoint paths broke resume and calibration after the project moved | `calibrate` raised; `train` would silently retrain three seeds |
  | MED | Label order was an unenforced contract between training and decoding | `assert_label_contract` now checked at config load, model load, and artifact verification |
  | MED | `run_all.sh` never persisted `final_verify.json`, so the cited evidence went stale on every rerun | file still held the previous run's path and bundle hash |
  | LOW | `rrn_valid` duplicated with divergent century rules | `000229-1000006` valid under one, invalid under the other |
  | LOW | `validate_dataset` ignored configured counts; docs misattributed phones/emails to Faker; STATUS cited a nonexistent plan file | fixed |

- Test suite grew 50 -> 62. The new corpus-level guard asserting that every
  generated structured value is recoverable by its validator is what surfaced
  the `EMAIL` defect.
- A follow-up cleanup pass removed the pre-review checkpoints, thresholds,
  bundle, and metrics once the corrected run was verified, along with five
  epoch checkpoints that no manifest or command referenced, stale build
  metadata, and regenerable caches. That reclaimed 7.5 GB (17.3 GB to 9.8 GB).
  Dead code went with it: `candidate_span_keys`, `TokenWindow.to_dict`, the
  unused `decode_bio(id2label=...)` path, unconsumed training-batch fields,
  discarded per-record latency timing, four unused imports, and the `raw_dir`
  config key. Three copies of the SHA-256 helper collapsed into
  `schema.sha256_path`. The corpus manifest now records file names rather than
  absolute paths. `scripts/run_all.sh` was rerun end to end afterwards
  and reproduced identical data hashes, the identical bundle hash, and
  identical metrics.

## Blockers

- None.

## Open recommendations

- Compute a real per-epoch validation loss so the checkpoint tie-break is a
  generalisation signal rather than training loss. Requires a retrain.
- The benchmark is saturated; add harder held-out phrasing if a discriminating
  score is wanted. See `docs/design.md` for the recorded limitations.
- Switch to dynamic padding for a pure speedup that changes no result.

## Actual results

Preflight: `df -h .` reported 83 GB available on a 227 GB filesystem; `nvidia-smi` reported an RTX 3060 with 6144 MiB VRAM; base `python3 --version` reported 3.13.11; `uv python install 3.11` installed CPython 3.11.15.

Environment verification: `uv sync` resolved 54 packages. A first interrupted sync left partial CUDA libraries; the isolated-cache repair reinstalled `torch==2.13.0` and `transformers==4.57.6`, then reinstalled `nvidia-cudnn-cu13==9.20.0.48`. Direct verification printed `torch 2.13.0+cu130`, `cuda True`, and `device NVIDIA GeForce RTX 3060 Laptop GPU`. Import takes about 30 seconds when the project sits on a mounted Windows filesystem under WSL.

Test gates: the initial schema suite failed during collection because `bilingual_pii.schema` did not exist; after the minimal implementation, `.venv/bin/pytest tests/test_schema.py -q` printed 12 passing tests and `.venv/bin/pytest -q` printed 13 passing tests.

Final gates: `.venv/bin/pytest tests -q` passed 62 tests; `bash
scripts/run_all.sh` exited 0 after regenerating the corpus, training all
three seeds from scratch on the RTX 3060 (9,102 s, 9,158 s, and 6,913 s),
recalibrating, rebuilding, evaluating the held-out test split, verifying the
bundle, and running the offline CPU proof. Peak evaluation VRAM was 957 MB and
scoring 9,000 test records took 85.4 s.

Post-review generalisation probe on text outside the templates: real US, UK, and
Korean phone formats, real emails, real Korean addresses, and unseen Korean
names are all recovered exactly. Two failures are recorded that the corpus
cannot expose — `LG화학` splits into `LG`/`화학과`, and `2026-03-04` in a no-PII
sentence is redacted as `PHONE` at score `1.000` because validators are additive
and cannot veto a confident model span.
