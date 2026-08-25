import math

from bilingual_pii.infer import (
    THRESHOLD_GRID,
    aggregate_window_predictions,
    calibrate_thresholds,
    decode_bio,
    filter_candidates,
    redact_text,
)
from bilingual_pii.rules import Candidate
from bilingual_pii.schema import Entity
from bilingual_pii.tokenize_data import LABEL2ID


def _row(label: str, score: float) -> list[float]:
    values = [0.001] * len(LABEL2ID)
    values[LABEL2ID[label]] = score
    return values


def test_decode_treats_orphan_i_as_b_and_logs_count(caplog):
    offsets = [(0, 4), (4, 7)]
    probabilities = [_row("I-PER", 0.9), _row("I-PER", 0.8)]

    with caplog.at_level("WARNING"):
        decoded = decode_bio(offsets, probabilities, "JaneKim")

    assert decoded.orphan_i_count == 1
    assert [(item.start, item.end, item.type, item.text) for item in decoded.candidates] == [
        (0, 7, "PER", "JaneKim")
    ]
    assert "orphan I-PER" in caplog.text


def test_decode_trims_only_whitespace_and_keeps_punctuation():
    whitespace = decode_bio([(0, 5)], [_row("B-PER", 0.9)], "Jane ")
    punctuation = decode_bio([(0, 5)], [_row("B-PER", 0.9)], "Jane,")

    assert whitespace.candidates[0].text == "Jane"
    assert punctuation.candidates[0].text == "Jane,"
    assert punctuation.candidates[0].end == 5


def test_duplicate_windows_use_mean_log_probability():
    offsets = [(0, 4), (4, 7)]
    decoded = aggregate_window_predictions(
        [
            (offsets, [_row("B-PER", 0.8), _row("I-PER", 0.7)]),
            (offsets, [_row("B-PER", 0.4), _row("I-PER", 0.5)]),
        ],
        "JaneKim",
    )

    expected = math.exp((math.log(math.sqrt(0.8 * 0.4)) + math.log(math.sqrt(0.7 * 0.5))) / 2)
    assert len(decoded.candidates) == 1
    assert math.isclose(decoded.candidates[0].score, expected, rel_tol=1e-6)


def test_threshold_calibration_uses_validation_only_and_f2_precision_floor():
    gold = {"r1": [Entity(0, 4, "PER", "Jane")]}
    candidates = {
        "r1": [
            Candidate(0, 4, "PER", 0.8, text="Jane"),
            Candidate(5, 9, "PER", 0.2, text="Kim"),
        ]
    }

    result = calibrate_thresholds(gold, candidates)

    assert result["PER"]["threshold"] == 0.25
    assert result["PER"]["precision_floor_met"] is True
    assert result["PER"]["f2"] == 1.0
    assert list(THRESHOLD_GRID) == [round(value / 100, 2) for value in range(10, 100, 5)]


def test_calibration_scores_the_spans_inference_actually_serves():
    """A validated rule span bypasses thresholds, so calibration must count it too."""
    gold = {"r1": [Entity(0, 5, "EMAIL", "abcde")]}
    candidates = {
        "r1": [
            Candidate(0, 5, "EMAIL", 0.30, validated=False, source="model", text="abcde"),
            Candidate(0, 5, "EMAIL", 1.00, validated=True, source="email-rule", text="abcde"),
        ]
    }

    result = calibrate_thresholds(gold, candidates)

    for threshold in THRESHOLD_GRID:
        served = filter_candidates(candidates["r1"], {"EMAIL": threshold})
        assert [(item.start, item.end) for item in served] == [(0, 5)]
    assert result["EMAIL"]["recall"] == 1.0
    assert result["EMAIL"]["precision"] == 1.0


def test_threshold_calibration_reports_floor_shortfall():
    gold = {"r1": [Entity(0, 4, "PER", "Jane")]}
    candidates = {"r1": [Candidate(5, 9, "PER", 0.8, text="Kim")]}

    result = calibrate_thresholds(gold, candidates)

    assert result["PER"]["precision_floor_met"] is False
    assert result["PER"]["shortfall"] is True


def test_redaction_is_deterministic_and_right_to_left():
    text = "Email Jane at jane@example.com."
    spans = [
        Candidate(6, 10, "PER", 0.8, text="Jane"),
        Candidate(14, 30, "EMAIL", 0.9, text="jane@example.com"),
    ]

    assert redact_text(text, spans) == "Email [PER] at [EMAIL]."
    assert redact_text(text, list(reversed(spans))) == "Email [PER] at [EMAIL]."
