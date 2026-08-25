"""GPU fine-tuning and reproducible checkpoint manifests."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .metrics import score_by_type
from .schema import Entity, Record, load_jsonl, sha256_path
from .tokenize_data import TokenWindow, align_record, assert_label_contract

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str
    revision: str
    labels: tuple[str, ...]
    data_dir: Path
    artifacts_dir: Path
    max_length: int
    stride: int
    seeds: tuple[int, ...]
    learning_rate: float
    epochs: int
    physical_batch_size: int
    gradient_accumulation_steps: int
    eval_batch_size: int
    weight_decay: float
    warmup_ratio: float
    gradient_clip_norm: float
    early_stopping_patience: int
    fp16: bool
    gradient_checkpointing: bool
    device: str
    allow_cpu_training: bool


def load_training_config(path: str | Path) -> TrainingConfig:
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    model = values["model"]
    data = values["data"]
    tokenizer = values["tokenizer"]
    training = values["training"]
    if training.get("device") != "cuda" or training.get("allow_cpu_training", False):
        raise ValueError("CUDA training is required; CPU-only training is disabled")
    if int(training["physical_batch_size"]) < 1 or int(training["gradient_accumulation_steps"]) < 1:
        raise ValueError("batch size and gradient accumulation must be positive")
    labels = tuple(str(label) for label in model["labels"])
    assert_label_contract(labels)
    return TrainingConfig(
        model_name=str(model["name"]),
        revision=str(model["revision"]),
        labels=labels,
        data_dir=Path(str(data["processed_dir"])),
        artifacts_dir=Path(str(values["artifacts_dir"])),
        max_length=int(tokenizer["max_length"]),
        stride=int(tokenizer["stride"]),
        seeds=tuple(int(seed) for seed in training["seeds"]),
        learning_rate=float(training["learning_rate"]),
        epochs=int(training["epochs"]),
        physical_batch_size=int(training["physical_batch_size"]),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        eval_batch_size=int(training["eval_batch_size"]),
        weight_decay=float(training["weight_decay"]),
        warmup_ratio=float(training["warmup_ratio"]),
        gradient_clip_norm=float(training["gradient_clip_norm"]),
        early_stopping_patience=int(training["early_stopping_patience"]),
        fp16=bool(training["fp16"]),
        gradient_checkpointing=bool(training["gradient_checkpointing"]),
        device=str(training["device"]),
        allow_cpu_training=bool(training["allow_cpu_training"]),
    )


def select_checkpoint(manifests: Iterable[Mapping[str, object]]) -> str:
    """Pick the best run by validation macro-F1, then training epoch loss, then seed.

    The returned checkpoint is stored relative to the artifacts directory so a
    manifest stays usable after the project is moved or copied.
    """
    values = list(manifests)
    if not values:
        raise ValueError("at least one checkpoint manifest is required")
    selected = max(
        values,
        key=lambda value: (
            float(value["validation_macro_f1"]),
            -float(value["train_epoch_loss"]),
            -int(value["seed"]),
        ),
    )
    return str(selected["checkpoint"])


def portable_hyperparameters(config: TrainingConfig, project_root: Path) -> dict[str, object]:
    """Serialise the config with directories relative to the project.

    `data_dir` and `artifacts_dir` are resolved absolute paths at runtime. Writing
    them verbatim would stamp one machine's layout into every manifest, checkpoint,
    and bundle, so they are recorded relative to the project root instead.
    """
    values = asdict(config)
    for key in ("data_dir", "artifacts_dir"):
        path = Path(values[key])
        try:
            values[key] = path.resolve().relative_to(project_root).as_posix()
        except ValueError:
            values[key] = path.as_posix()
    return values


def _set_seed(seed: int, torch) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _WindowDataset:
    """Only the three tensors the training step consumes; provenance stays on the window."""

    def __init__(self, windows: list[TokenWindow], torch) -> None:
        self.samples = [
            {
                "input_ids": torch.tensor(window.input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(window.attention_mask, dtype=torch.long),
                "labels": torch.tensor(window.labels, dtype=torch.long),
            }
            for window in windows
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        return self.samples[index]


def _collate(batch: list[dict[str, object]], torch) -> dict[str, object]:
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
    }


def _make_windows(records: list[Record], tokenizer, config: TrainingConfig) -> list[TokenWindow]:
    windows: list[TokenWindow] = []
    for record in records:
        windows.extend(align_record(record, tokenizer, config.max_length, config.stride))
    return windows


def _predict_records(model, tokenizer, records: list[Record], config: TrainingConfig) -> dict[str, list]:
    from .infer import predict_records

    candidates = predict_records(
        model,
        tokenizer,
        records,
        device=config.device,
        max_length=config.max_length,
        stride=config.stride,
        thresholds=0.0,
        include_rules=True,
        batch_size=config.eval_batch_size,
    )
    return {
        record.id: [
            Entity(item.start, item.end, item.type, record.text[item.start : item.end])
            for item in candidates[record.id]
        ]
        for record in records
    }


def _validation_macro_f1(records: list[Record], predictions: Mapping[str, Iterable]) -> tuple[float, dict]:
    by_type = score_by_type(records, predictions)
    macro_f1 = sum(result.f1 for result in by_type.values()) / len(by_type)
    return macro_f1, {entity_type: result.to_dict() for entity_type, result in by_type.items()}


def train_one_seed(
    config: TrainingConfig,
    seed: int,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    smoke_test: bool = False,
) -> dict:
    """Fine-tune one seed and return its immutable run manifest."""
    import torch
    from torch.nn.utils import clip_grad_norm_
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU-only training is refused")
    _set_seed(seed, torch)
    data_root = Path(data_dir or config.data_dir)
    artifacts_root = Path(output_dir or config.artifacts_dir)
    hyperparameters = portable_hyperparameters(config, PROJECT_ROOT)
    run_root = artifacts_root / "runs" / f"seed-{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"[pii] seed={seed} loading pinned model", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, revision=config.revision, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        config.model_name,
        revision=config.revision,
        num_labels=len(config.labels),
        id2label={index: label for index, label in enumerate(config.labels)},
        label2id={label: index for index, label in enumerate(config.labels)},
    )
    model.config.use_cache = False
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(config.device)

    train_records = load_jsonl(data_root / "train.jsonl")
    validation_records = load_jsonl(data_root / "validation.jsonl")
    if smoke_test:
        train_records = train_records[: max(20, config.physical_batch_size * config.gradient_accumulation_steps)]
        validation_records = validation_records[:100]
    train_windows = _make_windows(train_records, tokenizer, config)
    print(f"[pii] seed={seed} train_windows={len(train_windows)}", flush=True)
    dataset = _WindowDataset(train_windows, torch)
    loader = DataLoader(
        dataset,
        batch_size=config.physical_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=lambda batch: _collate(batch, torch),
        pin_memory=True,
    )
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    updates_per_epoch = math.ceil(len(loader) / config.gradient_accumulation_steps)
    total_updates = max(1, updates_per_epoch * config.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=math.ceil(total_updates * config.warmup_ratio),
        num_training_steps=total_updates,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.fp16)
    best_f1 = -1.0
    best_train_loss = float("inf")
    best_checkpoint: Path | None = None
    stale_epochs = 0
    update_steps = 0
    epoch_losses: list[float] = []

    for epoch in range(config.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        for step, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(config.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(config.device, non_blocking=True)
            labels = batch["labels"].to(config.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=config.fp16):
                loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
            losses.append(float(loss.detach().cpu()))
            scaler.scale(loss / config.gradient_accumulation_steps).backward()
            if (step + 1) % config.gradient_accumulation_steps == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update_steps += 1
                if smoke_test and update_steps >= 1:
                    break
            if (step + 1) % 1000 == 0:
                print(
                    f"[pii] seed={seed} epoch={epoch + 1} step={step + 1}/{len(loader)}",
                    flush=True,
                )
        epoch_loss = sum(losses) / max(1, len(losses))
        epoch_losses.append(epoch_loss)
        print(
            f"[pii] seed={seed} epoch={epoch + 1} loss={epoch_loss:.6f} updates={update_steps}",
            flush=True,
        )
        if smoke_test:
            break
        predictions = _predict_records(model, tokenizer, validation_records, config)
        validation_f1, validation_by_type = _validation_macro_f1(validation_records, predictions)
        if validation_f1 > best_f1 or (validation_f1 == best_f1 and epoch_loss < best_train_loss):
            best_f1 = validation_f1
            best_train_loss = epoch_loss
            stale_epochs = 0
            best_checkpoint = run_root / f"checkpoint-epoch-{epoch + 1}"
            best_checkpoint.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(best_checkpoint)
            (best_checkpoint / "training_config.json").write_text(
                json.dumps(hyperparameters, default=str, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        else:
            stale_epochs += 1
            if stale_epochs >= config.early_stopping_patience:
                break

    if smoke_test:
        best_f1 = 0.0
        best_train_loss = epoch_losses[-1] if epoch_losses else 0.0
    if best_checkpoint is None:
        best_checkpoint = run_root / "checkpoint-smoke"
        best_checkpoint.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(best_checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(best_checkpoint)
    manifest = {
        "seed": seed,
        "checkpoint": best_checkpoint.relative_to(artifacts_root).as_posix(),
        "model_name": config.model_name,
        "model_revision": config.revision,
        "validation_macro_f1": best_f1,
        "train_epoch_loss": best_train_loss,
        "validation_by_type": locals().get("validation_by_type", {}),
        "epochs_completed": len(epoch_losses),
        "optimizer_updates": update_steps,
        "duration_seconds": time.time() - started,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "train_sha256": sha256_path(data_root / "train.jsonl"),
        "validation_sha256": sha256_path(data_root / "validation.jsonl"),
        "hyperparameters": hyperparameters,
    }
    manifest_path = run_root / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, default=str, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
