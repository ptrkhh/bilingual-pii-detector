#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUTPUT_DIR="${PII_OUTPUT_DIR:-$ROOT}"
DEVICE="${PII_DEVICE:-auto}"
PYTHON="${PII_PYTHON:-$ROOT/.venv/bin/python}"
CONFIG="$ROOT/configs/default.json"
DATA_DIR="$OUTPUT_DIR/data/processed"
ARTIFACT_DIR="$OUTPUT_DIR/artifacts"
REPORT_DIR="$OUTPUT_DIR/reports"
RUN_LOG="$REPORT_DIR/run.log"

if [[ ! -x "$PYTHON" ]]; then
  echo "missing Python environment: $PYTHON" >&2
  exit 2
fi

export PII_OUTPUT_DIR="$OUTPUT_DIR"
mkdir -p "$DATA_DIR" "$ARTIFACT_DIR" "$REPORT_DIR"
: > "$RUN_LOG"

run() {
  "$@" 2>&1 | tee -a "$RUN_LOG"
}

cd "$ROOT"
run "$PYTHON" -m bilingual_pii.cli generate --config "$CONFIG" --output-dir "$DATA_DIR"
run "$PYTHON" -m bilingual_pii.cli validate --config "$CONFIG"
run "$PYTHON" -m bilingual_pii.cli audit --config "$CONFIG" --output "$REPORT_DIR/data_audit.jsonl"

for seed in 17 29 43; do
  run "$PYTHON" -m bilingual_pii.cli train --config "$CONFIG" --seed "$seed"
done

run "$PYTHON" -m bilingual_pii.cli calibrate \
  --config "$CONFIG" \
  --split validation \
  --device "$DEVICE" \
  --output "$ARTIFACT_DIR/thresholds.json"
run "$PYTHON" -m bilingual_pii.cli bundle \
  --config "$CONFIG" \
  --thresholds "$ARTIFACT_DIR/thresholds.json" \
  --output "$ARTIFACT_DIR/model"
run "$PYTHON" -m bilingual_pii.cli evaluate \
  --config "$CONFIG" \
  --split test \
  --device "$DEVICE" \
  --model "$ARTIFACT_DIR/model" \
  --thresholds "$ARTIFACT_DIR/thresholds.json" \
  --output "$REPORT_DIR/metrics.json"

OFFLINE_JSON="$REPORT_DIR/offline_prediction.json"
OFFLINE_STDERR="$REPORT_DIR/offline_prediction.stderr.log"
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PYTHON" -m bilingual_pii.cli predict \
  --model "$ARTIFACT_DIR/model" \
  --device cpu \
  --text "Please email 김민준 at minjun@example.com." \
  > "$OFFLINE_JSON" \
  2> "$OFFLINE_STDERR"
tee -a "$RUN_LOG" < "$OFFLINE_JSON"
if [[ -s "$OFFLINE_STDERR" ]]; then
  tee -a "$RUN_LOG" < "$OFFLINE_STDERR" >&2
fi

test -s "$ARTIFACT_DIR/model/config.json"
test -s "$ARTIFACT_DIR/model/thresholds.json"
test -s "$REPORT_DIR/metrics.json"
test -s "$REPORT_DIR/metrics.md"
test -s "$OFFLINE_JSON"
run "$PYTHON" -c \
  'import json, sys; p=json.load(open(sys.argv[1], encoding="utf-8")); assert p["device"] == "cpu"; assert p["network"] == "not used; local_files_only=true"; assert p["spans"]' \
  "$OFFLINE_JSON"
FINAL_VERIFY_JSON="$REPORT_DIR/final_verify.json"
FINAL_VERIFY_STDERR="$REPORT_DIR/final_verify.stderr.log"
"$PYTHON" -m bilingual_pii.cli verify-artifact --model "$ARTIFACT_DIR/model" \
  > "$FINAL_VERIFY_JSON" \
  2> "$FINAL_VERIFY_STDERR"
tee -a "$RUN_LOG" < "$FINAL_VERIFY_JSON"
test -s "$FINAL_VERIFY_JSON"
run "$PYTHON" -c \
  'import json, sys; v=json.load(open(sys.argv[1], encoding="utf-8")); assert v["ok"] is True; assert v["bundle_sha256"]' \
  "$FINAL_VERIFY_JSON"
echo "bilingual-pii-detector complete: $OUTPUT_DIR"
