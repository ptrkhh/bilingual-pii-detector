"""Offline model decoding, calibration, hybrid merge, and redaction."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import logging
import math
from typing import Iterable, Mapping, Sequence

from .metrics import SpanKey, score_spans
from .rules import Candidate, find_structured_candidates, merge_candidates
from .schema import Entity, SUPPORTED_TYPES
from .tokenize_data import ID2LABEL, align_record


LOGGER = logging.getLogger(__name__)
THRESHOLD_GRID = tuple(round(value / 100, 2) for value in range(10, 100, 5))
_EPSILON = 1e-12


@dataclass(frozen=True)
class DecodeResult:
    candidates: tuple[Candidate, ...]
    orphan_i_count: int = 0


def _type_threshold(thresholds: Mapping[str, float] | float | None, type_: str) -> float:
    if thresholds is None:
        return 0.0
    if isinstance(thresholds, Mapping):
        return float(thresholds.get(type_, 0.0))
    return float(thresholds)


def _geometric_mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return math.exp(sum(math.log(max(float(value), _EPSILON)) for value in values) / len(values))


def decode_bio(
    offset_mapping: Sequence[tuple[int, int]],
    probabilities: Sequence[Sequence[float]],
    text: str,
    thresholds: Mapping[str, float] | float | None = None,
    log_orphans: bool = True,
) -> DecodeResult:
    """Decode one token sequence, repairing orphan I-tags as new B-tags."""
    candidates: list[Candidate] = []
    orphan_i_count = 0
    current_type: str | None = None
    current_start: int | None = None
    current_end: int | None = None
    current_scores: list[float] = []
    first_orphan_type: str | None = None

    def flush() -> None:
        nonlocal current_type, current_start, current_end, current_scores
        if current_type is None or current_start is None or current_end is None:
            current_type = current_start = current_end = None
            current_scores = []
            return
        start, end = current_start, current_end
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            score = _geometric_mean(current_scores)
            if score >= _type_threshold(thresholds, current_type):
                candidates.append(
                    Candidate(
                        start=start,
                        end=end,
                        type=current_type,
                        score=score,
                        validated=False,
                        source="model",
                        text=text[start:end],
                    )
                )
        current_type = current_start = current_end = None
        current_scores = []

    for (raw_start, raw_end), row in zip(offset_mapping, probabilities):
        start, end = int(raw_start), int(raw_end)
        if end <= start or not row:
            flush()
            continue
        best_id = max(range(len(row)), key=lambda index: float(row[index]))
        label = ID2LABEL.get(best_id, "O")
        if label == "O":
            flush()
            continue
        prefix, entity_type = label.split("-", 1) if "-" in label else ("O", "")
        if prefix == "B":
            flush()
            current_type, current_start, current_end = entity_type, start, end
            current_scores = [float(row[best_id])]
            continue
        if prefix != "I" or entity_type not in SUPPORTED_TYPES:
            flush()
            continue
        if current_type != entity_type or current_start is None or current_end is None:
            flush()
            orphan_i_count += 1
            if first_orphan_type is None:
                first_orphan_type = entity_type
            current_type, current_start, current_end = entity_type, start, end
            current_scores = [float(row[best_id])]
        else:
            current_end = max(current_end, end)
            current_scores.append(float(row[best_id]))
    flush()
    if orphan_i_count and log_orphans:
        LOGGER.warning("decoded %d orphan I-%s tag(s) as B-tags", orphan_i_count, first_orphan_type)
    return DecodeResult(tuple(candidates), orphan_i_count)


def _aggregate_probabilities(
    window_predictions: Iterable[tuple[Sequence[tuple[int, int]], Sequence[Sequence[float]]]],
) -> tuple[list[tuple[int, int]], list[list[float]]]:
    log_values: dict[tuple[int, int], list[list[float]]] = defaultdict(list)
    for offsets, probabilities in window_predictions:
        for offset, row in zip(offsets, probabilities):
            start, end = int(offset[0]), int(offset[1])
            if end <= start or not row:
                continue
            log_values[(start, end)].append(
                [math.log(max(float(value), _EPSILON)) for value in row]
            )
    offsets = sorted(log_values, key=lambda pair: (pair[0], pair[1]))
    aggregated: list[list[float]] = []
    for offset in offsets:
        rows = log_values[offset]
        width = len(rows[0])
        aggregated.append(
            [math.exp(sum(row[index] for row in rows) / len(rows)) for index in range(width)]
        )
    return offsets, aggregated


def aggregate_window_predictions(
    window_predictions: Iterable[tuple[Sequence[tuple[int, int]], Sequence[Sequence[float]]]],
    text: str,
    thresholds: Mapping[str, float] | float | None = None,
    log_orphans: bool = True,
) -> DecodeResult:
    """Mean token log-probabilities over duplicate offsets, then decode BIO."""
    offsets, probabilities = _aggregate_probabilities(window_predictions)
    return decode_bio(offsets, probabilities, text, thresholds=thresholds, log_orphans=log_orphans)


def merge_scored_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    """Collapse exact duplicate spans using a geometric mean of their scores."""
    groups: dict[tuple[int, int, str], list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        groups[(candidate.start, candidate.end, candidate.type)].append(candidate)
    collapsed: list[Candidate] = []
    for group in groups.values():
        first = sorted(group, key=lambda item: (item.source, item.text))[0]
        collapsed.append(
            replace(
                first,
                score=_geometric_mean([item.score for item in group]),
                validated=any(item.validated for item in group),
                source="hybrid" if len({item.source for item in group}) > 1 else first.source,
            )
        )
    return merge_candidates(collapsed)


def filter_candidates(
    candidates: Iterable[Candidate],
    thresholds: Mapping[str, float] | float | None,
) -> list[Candidate]:
    """Apply frozen model thresholds while retaining validated rule candidates."""
    return merge_scored_candidates(
        item
        for item in candidates
        if item.validated or item.score >= _type_threshold(thresholds, item.type)
    )


def _span_key(record_id: str, item: Entity | Candidate) -> SpanKey:
    return SpanKey(record_id, item.start, item.end, item.type)


def _f2(result) -> float:
    denominator = 4 * result.precision + result.recall
    return 5 * result.precision * result.recall / denominator if denominator else 0.0


def calibrate_thresholds(
    gold_by_record: Mapping[str, Iterable[Entity | SpanKey]],
    candidates_by_record: Mapping[str, Iterable[Candidate]],
    precision_floor: float = 0.90,
) -> dict[str, dict[str, float | int | bool]]:
    """Select per-type validation thresholds using exact-span F2.

    Each grid point is scored through ``filter_candidates``, the same function that
    serves predictions, so a calibrated threshold describes what inference will
    actually emit rather than a differently-merged approximation of it.
    """
    gold_keys = {
        record_id: {
            item if isinstance(item, SpanKey) else _span_key(record_id, item)
            for item in entities
        }
        for record_id, entities in gold_by_record.items()
    }
    candidate_lists = {
        record_id: list(items) for record_id, items in candidates_by_record.items()
    }
    result: dict[str, dict[str, float | int | bool]] = {}
    for entity_type in SUPPORTED_TYPES:
        evaluations: list[dict[str, float | int | bool]] = []
        for threshold in THRESHOLD_GRID:
            gold: set[SpanKey] = set()
            predicted: set[SpanKey] = set()
            for record_id, entities in gold_keys.items():
                gold.update(item for item in entities if item.type == entity_type)
                served = filter_candidates(
                    candidate_lists.get(record_id, []), {entity_type: threshold}
                )
                predicted.update(
                    _span_key(record_id, item)
                    for item in served
                    if item.type == entity_type
                )
            metrics = score_spans(gold, predicted)
            evaluations.append(
                {
                    "threshold": threshold,
                    "f2": _f2(metrics),
                    "precision": metrics.precision,
                    "recall": metrics.recall,
                    "tp": metrics.tp,
                    "fp": metrics.fp,
                    "fn": metrics.fn,
                    "support": metrics.support,
                    "predicted": len(predicted),
                    "precision_floor_met": bool(predicted) and metrics.precision >= precision_floor,
                }
            )
        eligible = [item for item in evaluations if item["precision_floor_met"]]
        pool = eligible or [item for item in evaluations if item["predicted"]]
        best = max(pool, key=lambda item: (float(item["f2"]), float(item["precision"]), float(item["recall"]))) if pool else evaluations[-1]
        result[entity_type] = {
            **best,
            "shortfall": not bool(best["precision_floor_met"]),
        }
    return result


def redact_text(text: str, spans: Iterable[Entity | Candidate]) -> str:
    """Replace accepted spans right-to-left so original offsets stay valid."""
    candidates = [
        item
        if isinstance(item, Candidate)
        else Candidate(item.start, item.end, item.type, validated=True, text=item.text)
        for item in spans
    ]
    redacted = text
    for item in sorted(merge_scored_candidates(candidates), key=lambda value: (value.start, value.end), reverse=True):
        redacted = redacted[: item.start] + f"[{item.type}]" + redacted[item.end :]
    return redacted


def predict_record(
    model,
    tokenizer,
    record,
    device: str,
    max_length: int = 256,
    stride: int = 64,
    thresholds: Mapping[str, float] | float | None = None,
    include_rules: bool = True,
) -> list[Candidate]:
    """Run a local token classifier plus validators on one record."""
    return predict_records(
        model,
        tokenizer,
        [record],
        device=device,
        max_length=max_length,
        stride=stride,
        thresholds=thresholds,
        include_rules=include_rules,
    )[record.id]


def predict_records(
    model,
    tokenizer,
    records: Sequence,
    device: str,
    max_length: int = 256,
    stride: int = 64,
    thresholds: Mapping[str, float] | float | None = None,
    include_rules: bool = True,
    batch_size: int = 32,
) -> dict[str, list[Candidate]]:
    """Batch local inference while aggregating duplicate windows per record."""
    import torch

    payloads: dict[str, list[tuple[Sequence[tuple[int, int]], Sequence[Sequence[float]]]]] = {
        record.id: [] for record in records
    }
    window_items = [
        (record.id, window)
        for record in records
        for window in align_record(record, tokenizer, max_length=max_length, stride=stride)
    ]
    record_by_id = {record.id: record for record in records}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(window_items), max(1, batch_size)):
            batch = window_items[start : start + max(1, batch_size)]
            input_ids = torch.tensor(
                [window.input_ids for _, window in batch], dtype=torch.long, device=device
            )
            attention_mask = torch.tensor(
                [window.attention_mask for _, window in batch], dtype=torch.long, device=device
            )
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probabilities = torch.softmax(logits, dim=-1).detach().cpu().tolist()
            for (record_id, window), rows in zip(batch, probabilities):
                payloads[record_id].append((window.offset_mapping, rows))

    predictions: dict[str, list[Candidate]] = {}
    orphan_total = 0
    for record_id, record in record_by_id.items():
        decoded = aggregate_window_predictions(payloads[record_id], record.text, log_orphans=False)
        orphan_total += decoded.orphan_i_count
        candidates = list(decoded.candidates)
        if include_rules:
            candidates.extend(find_structured_candidates(record.text))
        predictions[record_id] = filter_candidates(candidates, thresholds)
    if orphan_total:
        LOGGER.warning("decoded %d orphan I-tags as B-tags during batch inference", orphan_total)
    return predictions


