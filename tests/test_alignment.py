from dataclasses import dataclass

from bilingual_pii.schema import Entity, Record
from bilingual_pii.tokenize_data import (
    LABEL2ID,
    align_record,
    bio_to_spans,
    spans_to_bio,
)


@dataclass
class FakeTokenizer:
    windows: list[list[tuple[int, int]]]

    def __call__(self, text, **kwargs):
        return {
            "input_ids": [list(range(len(window))) for window in self.windows],
            "attention_mask": [[1] * len(window) for window in self.windows],
            "offset_mapping": self.windows,
            "special_tokens_mask": [
                [1 if start == end else 0 for start, end in window]
                for window in self.windows
            ],
            "overflow_to_sample_mapping": [0] * len(self.windows),
        }


def test_entity_split_across_subwords_gets_bio_labels():
    text = "Alice Kim"
    entity = Entity(0, 9, "PER", text)
    offsets = [(0, 0), (0, 2), (2, 5), (5, 9), (0, 0)]

    labels = spans_to_bio(offsets, (entity,))

    assert labels == [-100, LABEL2ID["B-PER"], LABEL2ID["I-PER"], LABEL2ID["I-PER"], -100]


def test_hangul_offsets_round_trip():
    text = "담당 김민준"
    entity = Entity(3, 6, "PER", "김민준")
    offsets = [(0, 0), (0, 2), (2, 3), (3, 6), (6, 7), (0, 0)]

    labels = spans_to_bio(offsets, (entity,))
    spans = bio_to_spans(offsets, labels, text)

    assert spans == [entity]


def test_punctuation_adjacent_to_entity_is_outside():
    text = "Email jane@example.com."
    entity = Entity(6, 22, "EMAIL", "jane@example.com")
    offsets = [(0, 0), (0, 6), (6, 22), (22, 23), (0, 0)]

    labels = spans_to_bio(offsets, (entity,))

    assert labels == [-100, LABEL2ID["O"], LABEL2ID["B-EMAIL"], LABEL2ID["O"], -100]


def test_long_record_preserves_window_identity_and_overlap():
    text = "0123456789abcdefghij"
    record = Record(
        id="long-1",
        language="en",
        text=text,
        entities=(Entity(8, 14, "PER", "89abcd"),),
        source="synthetic",
        template_family="test",
        seed=20260820,
    )
    tokenizer = FakeTokenizer(
        windows=[
            [(0, 0), (0, 5), (5, 10), (10, 14), (0, 0)],
            [(0, 0), (8, 12), (12, 17), (17, 20), (0, 0)],
        ]
    )

    windows = align_record(record, tokenizer, max_length=5, stride=2)

    assert [window.record_id for window in windows] == ["long-1", "long-1"]
    assert [window.window_index for window in windows] == [0, 1]
    assert windows[0].offset_mapping[2] == (5, 10)
    assert windows[1].offset_mapping[1] == (8, 12)


def test_special_and_padding_tokens_are_ignored():
    text = "Jane"
    entity = Entity(0, 4, "PER", text)
    offsets = [(0, 0), (0, 4), (0, 0), (0, 0)]

    labels = spans_to_bio(offsets, (entity,))

    assert labels[0] == -100
    assert labels[1] == LABEL2ID["B-PER"]
    assert labels[2:] == [-100, -100]
