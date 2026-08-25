import json

import pytest

from bilingual_pii.schema import Entity, Record, load_jsonl, write_jsonl


def make_record(text: str, entities: list[Entity]) -> Record:
    return Record(
        id="r-1",
        language="mixed",
        text=text,
        entities=tuple(entities),
        source="synthetic",
        template_family="test_family",
        seed=20260820,
    )


def test_ascii_span_round_trips(tmp_path):
    text = "Email Jane at jane@example.com."
    start = text.index("jane@example.com")
    entity = Entity(start, start + len("jane@example.com"), "EMAIL", "jane@example.com")

    record = make_record(text, [entity])
    restored = Record.from_dict(record.to_dict())

    assert restored == record
    assert restored.entities[0].text == text[entity.start : entity.end]

    path = tmp_path / "records.jsonl"
    write_jsonl(path, [record])
    assert load_jsonl(path) == [record]
    assert json.loads(path.read_text())["entities"][0]["type"] == "EMAIL"


def test_hangul_uses_code_point_indices():
    text = "담당자는 김민준입니다."
    value = "김민준"
    start = text.index(value)

    record = make_record(text, [Entity(start, start + len(value), "PER", value)])

    assert record.entities[0].start == 5
    assert text[record.entities[0].start : record.entities[0].end] == value


def test_mixed_text_after_emoji_uses_python_indices():
    text = "😀 Contact 김민준 at minjun@example.com"
    value = "김민준"
    start = text.index(value)

    record = make_record(text, [Entity(start, start + len(value), "PER", value)])

    assert record.entities[0].start == text.index(value)
    assert record.entities[0].end - record.entities[0].start == 3


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 2), (2, 2), (3, 2), (0, 100)],
)
def test_rejects_invalid_bounds(start, end):
    with pytest.raises(ValueError, match="bounds"):
        make_record("abc", [Entity(start, end, "PER", "a")])


def test_rejects_mismatched_substring():
    with pytest.raises(ValueError, match="substring"):
        make_record("abc", [Entity(0, 1, "PER", "b")])


def test_rejects_overlapping_entities():
    with pytest.raises(ValueError, match="overlap"):
        make_record(
            "Jane Kim",
            [
                Entity(0, 4, "PER", "Jane"),
                Entity(3, 8, "ORG", "e Kim"),
            ],
        )


def test_rejects_unsorted_entities():
    with pytest.raises(ValueError, match="sorted"):
        make_record(
            "Jane Kim",
            [
                Entity(5, 8, "PER", "Kim"),
                Entity(0, 4, "PER", "Jane"),
            ],
        )


def test_rejects_duplicate_spans():
    with pytest.raises(ValueError, match="duplicate"):
        make_record(
            "Jane",
            [Entity(0, 4, "PER", "Jane"), Entity(0, 4, "PER", "Jane")],
        )


def test_rejects_unsupported_type():
    with pytest.raises(ValueError, match="type"):
        make_record("Jane", [Entity(0, 4, "NAME", "Jane")])
