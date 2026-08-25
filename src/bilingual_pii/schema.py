"""Canonical records and exact Unicode span validation."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SUPPORTED_TYPES = ("PER", "RRN", "PHONE", "EMAIL", "ADDRESS", "CARD", "ORG")
SUPPORTED_LANGUAGES = ("en", "ko", "mixed")


@dataclass(frozen=True)
class Entity:
    start: int
    end: int
    type: str
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.start, int) or not isinstance(self.end, int):
            raise ValueError("Entity bounds must be integers")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("Entity bounds must be non-negative and start < end")
        if self.type not in SUPPORTED_TYPES:
            raise ValueError(f"Unsupported entity type: {self.type}")
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("Entity text must be a non-empty string")

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start,
            "end": self.end,
            "type": self.type,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "Entity":
        return cls(
            start=int(value["start"]),
            end=int(value["end"]),
            type=str(value["type"]),
            text=str(value["text"]),
        )


@dataclass(frozen=True)
class Record:
    id: str
    language: str
    text: str
    entities: tuple[Entity, ...]
    source: str
    template_family: str
    seed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "entities", tuple(self.entities))
        self.validate()

    def validate(self) -> None:
        if not self.id:
            raise ValueError("Record id must not be empty")
        if self.language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {self.language}")
        if not isinstance(self.text, str):
            raise ValueError("Record text must be a string")
        if unicodedata.normalize("NFC", self.text) != self.text:
            raise ValueError("Record text must be NFC")

        previous: Entity | None = None
        seen: set[tuple[int, int, str]] = set()
        for entity in self.entities:
            if entity.end > len(self.text):
                raise ValueError("Entity bounds exceed text bounds")
            if self.text[entity.start : entity.end] != entity.text:
                raise ValueError("Entity text does not match text substring")

            key = (entity.start, entity.end, entity.type)
            if key in seen:
                raise ValueError("duplicate entity span")
            seen.add(key)

            if previous is not None:
                if (entity.start, entity.end, entity.type) < (
                    previous.start,
                    previous.end,
                    previous.type,
                ):
                    raise ValueError("Entities must be sorted by start, end, type")
                if entity.start < previous.end:
                    raise ValueError("Entity spans overlap")
            previous = entity

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "language": self.language,
            "text": self.text,
            "entities": [entity.to_dict() for entity in self.entities],
            "source": self.source,
            "template_family": self.template_family,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "Record":
        return cls(
            id=str(value["id"]),
            language=str(value["language"]),
            text=str(value["text"]),
            entities=tuple(Entity.from_dict(item) for item in value["entities"]),  # type: ignore[arg-type]
            source=str(value["source"]),
            template_family=str(value["template_family"]),
            seed=int(value["seed"]),
        )


def _update_from_file(digest: "hashlib._Hash", path: Path) -> None:
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)


def sha256_path(path: str | Path) -> str:
    """Hash a file, or a directory as a sorted stream of relative paths and contents."""
    target = Path(path)
    digest = hashlib.sha256()
    if target.is_file():
        _update_from_file(digest, target)
        return digest.hexdigest()
    for child in sorted(item for item in target.rglob("*") if item.is_file()):
        digest.update(str(child.relative_to(target)).encode("utf-8"))
        _update_from_file(digest, child)
    return digest.hexdigest()


def load_jsonl(path: str | Path) -> list[Record]:
    records: list[Record] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(Record.from_dict(json.loads(line)))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid record at {path}:{line_number}: {exc}") from exc
    return records


def write_jsonl(path: str | Path, records: Iterable[Record]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            record.validate()
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
