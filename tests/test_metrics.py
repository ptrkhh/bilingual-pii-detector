from bilingual_pii.metrics import MetricResult, SpanKey, score_by_language, score_by_type, score_spans
from bilingual_pii.schema import Entity, Record


def key(record_id: str, start: int, end: int, entity_type: str) -> SpanKey:
    return SpanKey(record_id, start, end, entity_type)


def test_perfect_match_scores_one():
    result = score_spans({key("r", 0, 4, "PER")}, {key("r", 0, 4, "PER")})

    assert result == MetricResult(tp=1, fp=0, fn=0, support=1, precision=1.0, recall=1.0, f1=1.0)


def test_wrong_boundary_scores_false_positive_and_false_negative():
    result = score_spans({key("r", 0, 4, "PER")}, {key("r", 0, 5, "PER")})

    assert (result.tp, result.fp, result.fn) == (0, 1, 1)
    assert result.f1 == 0.0


def test_wrong_type_scores_false_positive_and_false_negative():
    result = score_spans({key("r", 0, 4, "PER")}, {key("r", 0, 4, "ORG")})

    assert (result.tp, result.fp, result.fn) == (0, 1, 1)


def test_extra_and_missed_spans_are_counted():
    result = score_spans(
        {key("r", 0, 4, "PER"), key("r", 10, 20, "EMAIL")},
        {key("r", 0, 4, "PER"), key("r", 30, 34, "PHONE")},
    )

    assert (result.tp, result.fp, result.fn, result.support) == (1, 1, 1, 2)


def test_empty_gold_and_empty_predictions_are_zero_safe():
    assert score_spans(set(), set()).precision == 0.0
    assert score_spans(set(), {key("r", 0, 4, "PER")}).fp == 1
    assert score_spans({key("r", 0, 4, "PER")}, set()).fn == 1


def test_language_and_type_reports_include_zero_support_rows():
    records = [
        Record("en-1", "en", "Jane", (Entity(0, 4, "PER", "Jane"),), "synthetic", "t", 1),
        Record("ko-1", "ko", "이름", (Entity(0, 2, "PER", "이름"),), "synthetic", "t", 1),
    ]
    predictions = {"en-1": [Entity(0, 4, "PER", "Jane")], "ko-1": []}

    by_language = score_by_language(records, predictions)
    by_type = score_by_type(records, predictions)

    assert set(by_language) == {"en", "ko", "mixed", "overall"}
    assert set(by_type) == {"PER", "RRN", "PHONE", "EMAIL", "ADDRESS", "CARD", "ORG"}
    assert by_language["en"].tp == 1
    assert by_language["ko"].fn == 1
    assert by_type["EMAIL"].support == 0
