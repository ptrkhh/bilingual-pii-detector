"""Strict exact-span metrics for PII predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from .schema import Entity, Record, SUPPORTED_TYPES


@dataclass(frozen=True, order=True)
class SpanKey:
    record_id: str
    start: int
    end: int
    type: str

    @classmethod
    def from_entity(cls, record_id: str, entity: Entity) -> "SpanKey":
        return cls(record_id, entity.start, entity.end, entity.type)


@dataclass(frozen=True)
class MetricResult:
    tp: int
    fp: int
    fn: int
    support: int
    precision: float
    recall: float
    f1: float

    @classmethod
    def from_counts(cls, tp: int, fp: int, fn: int) -> "MetricResult":
        support = tp + fn
        precision_denominator = tp + fp
        recall_denominator = support
        precision = tp / precision_denominator if precision_denominator else 0.0
        recall = tp / recall_denominator if recall_denominator else 0.0
        f1_denominator = precision + recall
        f1 = 2 * precision * recall / f1_denominator if f1_denominator else 0.0
        return cls(tp, fp, fn, support, precision, recall, f1)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "support": self.support,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def score_spans(gold: Iterable[SpanKey], predicted: Iterable[SpanKey]) -> MetricResult:
    gold_set = set(gold)
    predicted_set = set(predicted)
    tp = len(gold_set & predicted_set)
    return MetricResult.from_counts(tp, len(predicted_set - gold_set), len(gold_set - predicted_set))


def _keys_for_records(records: Sequence[Record], predictions: Mapping[str, Iterable[Entity]]) -> tuple[set[SpanKey], set[SpanKey]]:
    gold: set[SpanKey] = set()
    predicted: set[SpanKey] = set()
    for record in records:
        gold.update(SpanKey.from_entity(record.id, entity) for entity in record.entities)
        predicted.update(SpanKey.from_entity(record.id, entity) for entity in predictions.get(record.id, ()))
    return gold, predicted


def score_by_language(
    records: Sequence[Record],
    predictions: Mapping[str, Iterable[Entity]],
) -> dict[str, MetricResult]:
    result: dict[str, MetricResult] = {}
    for language in ("en", "ko", "mixed"):
        language_records = [record for record in records if record.language == language]
        gold, predicted = _keys_for_records(language_records, predictions)
        result[language] = score_spans(gold, predicted)
    gold, predicted = _keys_for_records(records, predictions)
    result["overall"] = score_spans(gold, predicted)
    return result


def score_by_type(
    records: Sequence[Record],
    predictions: Mapping[str, Iterable[Entity]],
) -> dict[str, MetricResult]:
    gold, predicted = _keys_for_records(records, predictions)
    return {
        entity_type: score_spans(
            (key for key in gold if key.type == entity_type),
            (key for key in predicted if key.type == entity_type),
        )
        for entity_type in SUPPORTED_TYPES
    }
