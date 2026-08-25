"""Command-line entry points for the complete workflow."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any
import unicodedata

from .evaluate import evaluate_records
from .generate import audit_dataset, generate_dataset, split_counts, validate_dataset
from .infer import calibrate_thresholds, filter_candidates, predict_record, predict_records, redact_text
from .rules import find_structured_candidates
from .schema import Record, load_jsonl, sha256_path
from .tokenize_data import assert_label_contract
from .train import load_training_config, select_checkpoint, train_one_seed


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "bilingual_pii.json"


def _resolve(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _checkpoint_path(config, value: str) -> Path:
    """Resolve a manifest checkpoint, which is stored relative to the artifacts dir."""
    path = Path(value)
    return path if path.is_absolute() else config.artifacts_dir / path


def _recorded_path(path: Path) -> str:
    """Record provenance paths relative to the project so they survive a move."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _raw_config(path: Path) -> dict[str, Any]:
    values = json.loads(path.read_text(encoding="utf-8"))
    values["data"]["processed_dir"] = str(_resolve(values["data"]["processed_dir"]))
    values["data"]["template_dir"] = str(_resolve(values["data"]["template_dir"]))
    values["artifacts_dir"] = str(_resolve(values["artifacts_dir"]))
    return values


def _config(path: Path):
    return load_training_config(path)


def _config_paths(config):
    output_override = os.environ.get("PII_OUTPUT_DIR")
    if output_override:
        output_root = _resolve(output_override)
        return replace(
            config,
            data_dir=output_root / "data" / "processed",
            artifacts_dir=output_root / "artifacts" / "bilingual_pii",
        )
    return replace(config, data_dir=_resolve(config.data_dir), artifacts_dir=_resolve(config.artifacts_dir))


def _records(config, split: str) -> list:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unsupported split: {split}")
    return load_jsonl(config.data_dir / f"{split}.jsonl")


def _manifest_paths(config) -> list[Path]:
    return sorted((config.artifacts_dir / "runs").glob("seed-*/run_manifest.json"))


def _selected_checkpoint(config) -> Path:
    paths = _manifest_paths(config)
    if not paths:
        raise FileNotFoundError(f"no seed manifests under {config.artifacts_dir / 'runs'}")
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    checkpoint = _checkpoint_path(config, select_checkpoint(manifests))
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"selected checkpoint is missing: {checkpoint}")
    return checkpoint


def _device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _model_labels(model) -> tuple[str, ...]:
    id2label = model.config.id2label
    return tuple(str(id2label[index]) for index in range(len(id2label)))


def _load_local_model(model_dir: Path, device: str):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_dir, local_files_only=True)
    assert_label_contract(_model_labels(model))
    model.to(device)
    return model, tokenizer, torch


def _threshold_values(path: Path) -> dict[str, float]:
    values = json.loads(path.read_text(encoding="utf-8"))
    entries = values.get("thresholds", values)
    return {
        str(entity_type): float(entry["threshold"] if isinstance(entry, dict) else entry)
        for entity_type, entry in entries.items()
        if entity_type in {"PER", "RRN", "PHONE", "EMAIL", "ADDRESS", "CARD", "ORG"}
    }


def _language_for(text: str) -> str:
    has_hangul = bool(re.search(r"[\uac00-\ud7a3]", text))
    has_latin = bool(re.search(r"[A-Za-z]", text))
    if has_hangul and has_latin:
        return "mixed"
    return "ko" if has_hangul else "en"


def _cmd_generate(args: argparse.Namespace) -> dict:
    config_path = _resolve(args.config)
    return generate_dataset(_raw_config(config_path), output_dir=_resolve(args.output_dir) if args.output_dir else None)


def _cmd_validate(args: argparse.Namespace) -> dict:
    config_path = _resolve(args.config)
    config = _config_paths(_config(config_path))
    return validate_dataset(config.data_dir, split_counts(config_path))


def _cmd_audit(args: argparse.Namespace) -> dict[str, int]:
    config = _config_paths(_config(_resolve(args.config)))
    count = audit_dataset(config.data_dir, _resolve(args.output), sample_per_language=args.sample_per_language)
    return {"records": count, "output": _recorded_path(_resolve(args.output))}


def _cmd_train(args: argparse.Namespace) -> dict:
    config = _config_paths(_config(_resolve(args.config)))
    manifest_path = config.artifacts_dir / "runs" / f"seed-{int(args.seed)}" / "run_manifest.json"
    if manifest_path.is_file() and not args.smoke_test:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        checkpoint = _checkpoint_path(config, str(existing.get("checkpoint", "")))
        if "checkpoint-epoch-" in checkpoint.name and checkpoint.is_dir():
            existing["reused_existing_manifest"] = True
            return existing
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU-only training is refused")
    return train_one_seed(
        config,
        int(args.seed),
        data_dir=config.data_dir,
        output_dir=config.artifacts_dir,
        smoke_test=args.smoke_test,
    )


def _cmd_calibrate(args: argparse.Namespace) -> dict:
    config = _config_paths(_config(_resolve(args.config)))
    checkpoint = _resolve(args.model) if args.model else _selected_checkpoint(config)
    threshold_path = _resolve(args.output)
    device = _device(args.device)
    model, tokenizer, _ = _load_local_model(checkpoint, device)
    records = _records(config, args.split)
    predictions = predict_records(
        model,
        tokenizer,
        records,
        device=device,
        max_length=config.max_length,
        stride=config.stride,
        thresholds=0.0,
        include_rules=True,
        batch_size=config.eval_batch_size,
    )
    selected = calibrate_thresholds(
        {record.id: record.entities for record in records},
        predictions,
    )
    result = {
        "split": args.split,
        "data_sha256": sha256_path(config.data_dir / f"{args.split}.jsonl"),
        "checkpoint": _recorded_path(checkpoint),
        "checkpoint_sha256": sha256_path(checkpoint),
        "thresholds": selected,
    }
    _write_json(threshold_path, result)
    return result


def _cmd_bundle(args: argparse.Namespace) -> dict:
    config = _config_paths(_config(_resolve(args.config)))
    checkpoint = _resolve(args.model) if args.model else _selected_checkpoint(config)
    threshold_path = _resolve(args.thresholds)
    model_dir = _resolve(args.output)
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(checkpoint, model_dir, dirs_exist_ok=True)
    shutil.copy2(threshold_path, model_dir / "thresholds.json")
    _write_json(model_dir / "labels.json", {"labels": list(config.labels)})
    _write_json(
        model_dir / "bundle_manifest.json",
        {
            "checkpoint": _recorded_path(checkpoint),
            "checkpoint_sha256": sha256_path(checkpoint),
            "thresholds_sha256": sha256_path(threshold_path),
            "model_name": config.model_name,
            "model_revision": config.revision,
            "labels": list(config.labels),
        },
    )
    return {"model": _recorded_path(model_dir), "bundle_sha256": sha256_path(model_dir)}


def _cmd_evaluate(args: argparse.Namespace) -> dict:
    config = _config_paths(_config(_resolve(args.config)))
    model_dir = _resolve(args.model)
    thresholds_path = _resolve(args.thresholds) if args.thresholds else model_dir / "thresholds.json"
    thresholds = _threshold_values(thresholds_path)
    device = _device(args.device)
    model, tokenizer, torch = _load_local_model(model_dir, device)
    records = _records(config, args.split)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    tagger_predictions = predict_records(
        model,
        tokenizer,
        records,
        device=device,
        max_length=config.max_length,
        stride=config.stride,
        thresholds=thresholds,
        include_rules=False,
        batch_size=config.eval_batch_size,
    )
    rules_predictions = {record.id: find_structured_candidates(record.text) for record in records}
    predictions = {
        record.id: filter_candidates(
            [*tagger_predictions[record.id], *rules_predictions[record.id]], thresholds
        )
        for record in records
    }
    inference_seconds = time.perf_counter() - started
    report = evaluate_records(records, lambda record: predictions[record.id])
    tagger_report = evaluate_records(
        records, lambda record: tagger_predictions[record.id], redaction_example_limit=0
    )
    rules_report = evaluate_records(
        records, lambda record: rules_predictions[record.id], redaction_example_limit=0
    )
    report.update(
        {
            "split": args.split,
            "model": _recorded_path(model_dir),
            "model_revision": config.revision,
            "thresholds": _recorded_path(thresholds_path),
            "thresholds_sha256": sha256_path(thresholds_path),
            "device": device,
            "inference_seconds": inference_seconds,
            "ablation": {
                "tagger_only": {
                    "overall": tagger_report["overall"],
                    "by_language": tagger_report["by_language"],
                    "by_type": tagger_report["by_type"],
                },
                "rules_only": {
                    "overall": rules_report["overall"],
                    "by_language": rules_report["by_language"],
                    "by_type": rules_report["by_type"],
                },
                "hybrid": {
                    "overall": report["overall"],
                    "by_language": report["by_language"],
                    "by_type": report["by_type"],
                },
            },
            "latency_ms": {
                "mean": inference_seconds * 1000 / max(1, len(records)),
                "total": inference_seconds * 1000,
            },
        }
    )
    if device == "cuda":
        report["peak_vram_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
    output = _resolve(args.output)
    _write_json(output, report)
    _write_text(output.with_suffix(".md"), _metrics_markdown(report))
    return report


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8", newline="\n")


def _metrics_markdown(report: dict[str, object]) -> str:
    lines = [
        "# Metrics",
        "",
        f"- Split: `{report.get('split', 'unknown')}`",
        f"- Device: `{report.get('device', 'unknown')}`",
        f"- Records: {report['counts']['records']}",
        "",
        "## Overall",
        "",
        "| Precision | Recall | F1 | Support |",
        "|---:|---:|---:|---:|",
    ]
    overall = report["overall"]
    lines.append(
        f"| {overall['precision']:.4f} | {overall['recall']:.4f} | {overall['f1']:.4f} | {overall['support']} |"
    )
    lines.extend(["", "## By language", "", "| Language | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"])
    for language, metrics in report["by_language"].items():
        if language == "overall":
            continue
        lines.append(
            f"| {language} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | {metrics['support']} |"
        )
    lines.extend(["", "## By type", "", "| Type | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"])
    for entity_type, metrics in report["by_type"].items():
        lines.append(
            f"| {entity_type} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | {metrics['support']} |"
        )
    if "ablation" in report:
        lines.extend(["", "## Ablation overall F1", "", "| Pipeline | F1 | Precision | Recall |", "|---|---:|---:|---:|"])
        for name, values in report["ablation"].items():
            metrics = values["overall"]
            lines.append(
                f"| {name} | {metrics['f1']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def _cmd_verify_artifact(args: argparse.Namespace) -> dict:
    model_dir = _resolve(args.model)
    required = (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "thresholds.json",
        "labels.json",
        "bundle_manifest.json",
    )
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"artifact missing required files: {', '.join(missing)}")
    thresholds = _threshold_values(model_dir / "thresholds.json")
    expected = {"PER", "RRN", "PHONE", "EMAIL", "ADDRESS", "CARD", "ORG"}
    if set(thresholds) != expected:
        raise ValueError("threshold artifact does not cover all supported types")
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_dir, local_files_only=True)
    labels = _model_labels(model)
    assert_label_contract(labels)
    if tuple(json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))["labels"]) != labels:
        raise ValueError("labels.json does not match the bundled model's id2label")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    return {
        "ok": True,
        "model": _recorded_path(model_dir),
        "files": list(required),
        "bundle_sha256": sha256_path(model_dir),
        "parameter_count": parameter_count,
        "torch_version": torch.__version__,
        "network": "not used; local_files_only=true",
    }


def _cmd_predict(args: argparse.Namespace) -> dict:
    model_dir = _resolve(args.model)
    device = _device(args.device)
    model, tokenizer, _ = _load_local_model(model_dir, device)
    threshold_path = _resolve(args.thresholds) if args.thresholds else model_dir / "thresholds.json"
    thresholds = _threshold_values(threshold_path) if threshold_path.exists() else 0.0
    text = unicodedata.normalize("NFC", args.text)
    record = Record(
        id="interactive-0",
        language=_language_for(text),
        text=text,
        entities=(),
        source="interactive",
        template_family="interactive",
        seed=0,
    )
    started = time.perf_counter()
    candidates = predict_record(
        model,
        tokenizer,
        record,
        device=device,
        thresholds=thresholds,
        include_rules=True,
    )
    return {
        "text": text,
        "language": record.language,
        "spans": [
            {"start": item.start, "end": item.end, "type": item.type, "text": text[item.start : item.end]}
            for item in candidates
        ],
        "redacted_text": redact_text(text, candidates),
        "device": device,
        "latency_ms": (time.perf_counter() - started) * 1000,
        "network": "not used; local_files_only=true",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bilingual_pii")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate")
    generate.add_argument("--config", default=str(DEFAULT_CONFIG))
    generate.add_argument("--output-dir")
    generate.set_defaults(handler=_cmd_generate)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--config", default=str(DEFAULT_CONFIG))
    validate.set_defaults(handler=_cmd_validate)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--config", default=str(DEFAULT_CONFIG))
    audit.add_argument("--output", default="reports/data_audit.jsonl")
    audit.add_argument("--sample-per-language", type=int, default=30)
    audit.set_defaults(handler=_cmd_audit)

    train = subparsers.add_parser("train")
    train.add_argument("--config", default=str(DEFAULT_CONFIG))
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--smoke-test", action="store_true")
    train.set_defaults(handler=_cmd_train)

    calibrate = subparsers.add_parser("calibrate")
    calibrate.add_argument("--config", default=str(DEFAULT_CONFIG))
    calibrate.add_argument("--split", choices=("validation",), default="validation")
    calibrate.add_argument("--model")
    calibrate.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    calibrate.add_argument("--output", default="artifacts/thresholds.json")
    calibrate.set_defaults(handler=_cmd_calibrate)

    bundle = subparsers.add_parser("bundle")
    bundle.add_argument("--config", default=str(DEFAULT_CONFIG))
    bundle.add_argument("--model")
    bundle.add_argument("--thresholds", default="artifacts/thresholds.json")
    bundle.add_argument("--output", default="artifacts/model")
    bundle.set_defaults(handler=_cmd_bundle)

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--config", default=str(DEFAULT_CONFIG))
    evaluate.add_argument("--split", choices=("validation", "test"), default="test")
    evaluate.add_argument("--model", default="artifacts/model")
    evaluate.add_argument("--thresholds")
    evaluate.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    evaluate.add_argument("--output", default="reports/metrics.json")
    evaluate.set_defaults(handler=_cmd_evaluate)

    verify = subparsers.add_parser("verify-artifact")
    verify.add_argument("--model", default="artifacts/model")
    verify.set_defaults(handler=_cmd_verify_artifact)

    predict = subparsers.add_parser("predict")
    predict.add_argument("--model", default="artifacts/model")
    predict.add_argument("--thresholds")
    predict.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    predict.add_argument("--text", required=True)
    predict.set_defaults(handler=_cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = args.handler(args)
    print(json.dumps(result, default=str, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
