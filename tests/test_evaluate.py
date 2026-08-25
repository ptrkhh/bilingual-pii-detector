from bilingual_pii.evaluate import evaluate_records
from bilingual_pii.rules import Candidate
from bilingual_pii.schema import Entity, Record, SUPPORTED_TYPES


def _record(record_id: str, language: str) -> Record:
    text = "Contact Jane"
    return Record(
        id=record_id,
        language=language,
        text=text,
        entities=(Entity(8, 12, "PER", "Jane"),),
        source="test",
        template_family="family",
        seed=1,
    )


def test_evaluation_report_has_language_type_metrics_and_redaction_examples():
    records = [_record("en-1", "en"), _record("ko-1", "ko"), _record("mixed-1", "mixed")]

    report = evaluate_records(
        records,
        lambda record: [Candidate(8, 12, "PER", 0.9, text="Jane")],
    )

    assert set(report["by_language"]) == {"en", "ko", "mixed", "overall"}
    assert set(report["by_type"]) == set(SUPPORTED_TYPES)
    assert report["overall"]["f1"] == 1.0
    assert report["redaction_examples"][0]["redacted_text"] == "Contact [PER]"
    assert report["counts"]["records"] == 3
