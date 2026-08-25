import json
from dataclasses import replace
from pathlib import Path

import pytest

from bilingual_pii.cli import _checkpoint_path
from bilingual_pii.train import load_training_config, portable_hyperparameters, select_checkpoint


def test_training_config_requires_cuda(tmp_path: Path):
    config = json.loads(Path("configs/default.json").read_text())
    config["training"]["device"] = "cpu"
    path = tmp_path / "cpu.json"
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match="CUDA"):
        load_training_config(path)


def test_config_labels_must_match_the_decoder_contract(tmp_path: Path):
    """A reordered label list would silently relabel every prediction, not raise."""
    config = json.loads(Path("configs/default.json").read_text())
    labels = config["model"]["labels"]
    labels[1], labels[3] = labels[3], labels[1]
    path = tmp_path / "swapped.json"
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match="BIO contract"):
        load_training_config(path)


def test_training_config_loads_approved_memory_settings():
    config = load_training_config("configs/default.json")

    assert config.device == "cuda"
    assert config.fp16 is True
    assert config.gradient_checkpointing is True
    assert config.physical_batch_size == 2
    assert config.gradient_accumulation_steps == 16
    assert config.seeds == (17, 29, 43)


def test_checkpoint_selection_uses_f1_loss_then_seed():
    selected = select_checkpoint(
        [
            {"seed": 29, "checkpoint": "b", "validation_macro_f1": 0.80, "train_epoch_loss": 0.5},
            {"seed": 17, "checkpoint": "a", "validation_macro_f1": 0.80, "train_epoch_loss": 0.5},
            {"seed": 43, "checkpoint": "c", "validation_macro_f1": 0.79, "train_epoch_loss": 0.1},
        ]
    )

    assert selected == "a"


def test_manifest_checkpoints_resolve_against_the_artifacts_directory(tmp_path: Path):
    """A moved or copied project must still resolve its completed runs."""
    config = replace(load_training_config("configs/default.json"), artifacts_dir=tmp_path)

    relative = _checkpoint_path(config, "runs/seed-29/checkpoint-epoch-2")
    absolute = _checkpoint_path(config, str(tmp_path / "elsewhere"))

    assert relative == tmp_path / "runs" / "seed-29" / "checkpoint-epoch-2"
    assert absolute == tmp_path / "elsewhere"


def test_recorded_hyperparameters_never_embed_absolute_paths(tmp_path: Path):
    """One machine's layout must not be stamped into manifests, checkpoints, or bundles."""
    root = tmp_path / "project"
    config = replace(
        load_training_config("configs/default.json"),
        data_dir=root / "data" / "processed",
        artifacts_dir=root / "artifacts",
    )

    values = portable_hyperparameters(config, root)

    assert values["data_dir"] == "data/processed"
    assert values["artifacts_dir"] == "artifacts"
    assert not any(
        isinstance(value, str) and (value.startswith("/") or ":\\" in value)
        for value in values.values()
    )


def test_recorded_artifacts_contain_no_absolute_paths():
    """Guards every JSON the pipeline writes, not just the manifests."""
    written = [
        *Path("artifacts").rglob("run_manifest.json"),
        *Path("artifacts").rglob("training_config.json"),
        *Path("artifacts").rglob("bundle_manifest.json"),
        Path("artifacts/thresholds.json"),
        Path("data/processed/manifest.json"),
    ]
    for path in [p for p in written if p.is_file()]:
        text = path.read_text(encoding="utf-8")

        assert "/mnt/" not in text, path
        assert "/home/" not in text, path
        assert ":\\" not in text, path


def test_recorded_manifests_use_artifact_relative_checkpoints():
    """Whatever manifests exist must be portable and name the loss they hold."""
    for path in sorted(Path("artifacts/runs").glob("seed-*/run_manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = Path(manifest["checkpoint"])

        assert not checkpoint.is_absolute()
        assert "train_epoch_loss" in manifest
        assert "validation_loss" not in manifest
        assert (Path("artifacts") / checkpoint).is_dir()
