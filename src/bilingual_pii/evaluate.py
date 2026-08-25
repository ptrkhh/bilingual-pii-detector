"""Exact-span evaluation and JSON report construction."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

from .infer import redact_text
from .metrics import score_by_language, score_by_type
from .rules import Candidate, merge_candidates
from .schema import Entity, Record


def _as_entities(record: Record, values: Iterable[Candidate | Entity]) -> list[Entity]:
    candidates: list[Candidate] = []
    for value in values:
        if isinstance(value, Candidate):
            candidates.append(value)
        else:
            candidates.append(
                Candidate(value.start, value.end, value.type, validated=True, text=value.text)
            )
    entities: list[Entity] = []
    for item in merge_candidates(candidates):
        entities.append(Entity(item.start, item.end, item.type, record.text[item.start : item.end]))
    return entities


def _metric_dict(values: Mapping[str, object]) -> dict[str, dict[str, float | int]]:
    return {name: result.to_dict() for name, result in values.items()}  # type: ignore[union-attr]


def evaluate_records(
    records: Sequence[Record],
    predictor: Callable[[Record], Iterable[Candidate | Entity]],
    redaction_example_limit: int = 12,
) -> dict[str, object]:
    """Evaluate predictions once and return a stable, serializable report."""
    predictions: dict[str, list[Entity]] = {}
    examples: list[dict[str, object]] = []
    for record in records:
        predictions[record.id] = _as_entities(record, list(predictor(record)))
        if len(examples) < redaction_example_limit:
            examples.append(
                {
                    "id": record.id,
                    "language": record.language,
                    "text": record.text,
                    "redacted_text": redact_text(record.text, predictions[record.id]),
                    "predictions": [entity.to_dict() for entity in predictions[record.id]],
                }
            )

    by_language = _metric_dict(score_by_language(records, predictions))
    by_type = _metric_dict(score_by_type(records, predictions))
    overall = by_language["overall"]
    report = {
        "counts": {
            "records": len(records),
            "gold_entities": sum(len(record.entities) for record in records),
            "predicted_entities": sum(len(values) for values in predictions.values()),
        },
        "overall": overall,
        "by_language": by_language,
        "by_type": by_type,
        "redaction_examples": examples,
    }
    return report
