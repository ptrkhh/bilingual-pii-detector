"""Character-span to BIO alignment using fast-tokenizer offsets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .schema import Entity, Record, SUPPORTED_TYPES

LABEL_NAMES = ("O",) + tuple(
    label
    for entity_type in SUPPORTED_TYPES
    for label in (f"B-{entity_type}", f"I-{entity_type}")
)
LABEL2ID = {label: index for index, label in enumerate(LABEL_NAMES)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}


def assert_label_contract(labels: Sequence[str]) -> None:
    """Fail when a label ordering disagrees with the scheme used to decode.

    Training writes the model's `id2label` from the config file while decoding
    reads `LABEL_NAMES`. If the two ever diverge, every prediction is silently
    relabelled rather than raising, so the mismatch is checked explicitly.
    """
    if tuple(labels) != LABEL_NAMES:
        raise ValueError(
            f"label order breaks the BIO contract: expected {LABEL_NAMES}, got {tuple(labels)}"
        )


@dataclass(frozen=True)
class TokenWindow:
    record_id: str
    window_index: int
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    offset_mapping: tuple[tuple[int, int], ...]
    labels: tuple[int, ...]


def _as_windows(value: Any) -> list[list[Any]]:
    if value is None:
        return []
    values = value.tolist() if hasattr(value, "tolist") else value
    if not isinstance(values, list):
        return [[values]]
    if not values:
        return []
    if isinstance(values[0], (list, tuple)):
        return [list(window) for window in values]
    return [values]


def _find_entity(token_start: int, token_end: int, entities: Sequence[Entity]) -> int | None:
    overlaps = [
        (index, min(token_end, entity.end) - max(token_start, entity.start))
        for index, entity in enumerate(entities)
        if token_start < entity.end and entity.start < token_end
    ]
    if not overlaps:
        return None
    return max(overlaps, key=lambda item: item[1])[0]


def spans_to_bio(offset_mapping: Sequence[tuple[int, int]], entities: Sequence[Entity]) -> list[int]:
    labels: list[int] = []
    previous_entity: int | None = None
    for raw_start, raw_end in offset_mapping:
        start, end = int(raw_start), int(raw_end)
        if end <= start:
            labels.append(-100)
            previous_entity = None
            continue
        entity_index = _find_entity(start, end, entities)
        if entity_index is None:
            labels.append(LABEL2ID["O"])
            previous_entity = None
            continue
        entity = entities[entity_index]
        prefix = "I" if previous_entity == entity_index else "B"
        labels.append(LABEL2ID[f"{prefix}-{entity.type}"])
        previous_entity = entity_index
    return labels


def bio_to_spans(
    offset_mapping: Sequence[tuple[int, int]],
    labels: Sequence[int],
    text: str,
) -> list[Entity]:
    spans: list[Entity] = []
    current_type: str | None = None
    current_start: int | None = None
    current_end: int | None = None

    def flush() -> None:
        nonlocal current_type, current_start, current_end
        if current_type is not None and current_start is not None and current_end is not None:
            value = text[current_start:current_end]
            if value:
                spans.append(Entity(current_start, current_end, current_type, value))
        current_type = current_start = current_end = None

    for (raw_start, raw_end), label_id in zip(offset_mapping, labels):
        start, end = int(raw_start), int(raw_end)
        if end <= start or label_id == -100:
            continue
        label = ID2LABEL.get(int(label_id), "O")
        if label == "O":
            flush()
            continue
        prefix, entity_type = label.split("-", 1)
        if prefix == "B" or current_type != entity_type or current_end is None or start > current_end:
            flush()
            current_type, current_start, current_end = entity_type, start, end
        else:
            current_end = max(current_end, end)
    flush()
    return spans


def align_record(
    record: Record,
    tokenizer: Any,
    max_length: int = 256,
    stride: int = 64,
) -> list[TokenWindow]:
    encoded = tokenizer(
        record.text,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    input_windows = _as_windows(encoded["input_ids"])
    mask_windows = _as_windows(encoded.get("attention_mask"))
    offset_windows = _as_windows(encoded["offset_mapping"])
    windows: list[TokenWindow] = []
    for index, offsets in enumerate(offset_windows):
        input_ids = input_windows[index] if index < len(input_windows) else []
        attention = mask_windows[index] if index < len(mask_windows) else [1] * len(offsets)
        normalized_offsets = [(int(pair[0]), int(pair[1])) for pair in offsets]
        windows.append(
            TokenWindow(
                record_id=record.id,
                window_index=index,
                input_ids=tuple(int(value) for value in input_ids),
                attention_mask=tuple(int(value) for value in attention),
                offset_mapping=tuple(normalized_offsets),
                labels=tuple(spans_to_bio(normalized_offsets, record.entities)),
            )
        )
    return windows
