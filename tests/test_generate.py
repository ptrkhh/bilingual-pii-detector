import json
import os
import subprocess
import sys
from pathlib import Path

from bilingual_pii.generate import (
    generate_card,
    generate_kr_phone,
    generate_records,
    generate_rrn,
    generate_us_phone,
)
from bilingual_pii.rules import find_structured_candidates, luhn_valid, rrn_valid


TEMPLATE_DIR = Path("data/templates")


def test_every_generated_structured_value_is_recoverable_by_its_validator():
    """The corpus must not teach a format the deterministic validators reject.

    Each structured type has a validator that backstops the tagger, so a generated
    RRN, PHONE, EMAIL, or CARD that the validator cannot match is a corpus defect,
    not a modelling one.
    """
    validated = {"RRN", "PHONE", "EMAIL", "CARD"}
    for language in ("en", "ko", "mixed"):
        for split in ("train", "validation", "test"):
            for record in generate_records(language, split, 40, 20260820, TEMPLATE_DIR):
                found = {
                    (item.start, item.end, item.type)
                    for item in find_structured_candidates(record.text)
                }
                missed = [
                    entity
                    for entity in record.entities
                    if entity.type in validated
                    and (entity.start, entity.end, entity.type) not in found
                ]

                assert not missed, f"{language}/{split} {record.id}: {missed}"


def test_us_phones_use_the_north_american_format():
    assert generate_us_phone(0) == "+1 200-555-0000"
    assert generate_us_phone(110_000) == "+1 212-555-0000"  # 211 is an N11 service code
    assert len({generate_us_phone(ordinal) for ordinal in range(0, 400_000, 997)}) == len(
        range(0, 400_000, 997)
    )


def test_korean_phones_use_the_mobile_format():
    assert generate_kr_phone(0) == "010-1000-0000"
    assert len({generate_kr_phone(ordinal) for ordinal in range(0, 400_000, 997)}) == len(
        range(0, 400_000, 997)
    )


def test_rrn_formats_and_checksum():
    formatted = generate_rrn(17, compact=False)
    compact = generate_rrn(17, compact=True)

    assert len(formatted) == 14
    assert formatted[6] == "-"
    assert len(compact) == 13
    assert compact.replace("-", "") == formatted.replace("-", "")
    assert rrn_valid(formatted)


def test_cards_are_luhn_valid():
    for style in ("plain", "spaces", "hyphens"):
        value = generate_card(29, style=style)
        assert luhn_valid(value)
        assert 13 <= len(value.replace(" ", "").replace("-", "")) <= 19


def test_generation_is_deterministic():
    first = generate_records("mixed", "train", 40, 20260820, TEMPLATE_DIR)
    second = generate_records("mixed", "train", 40, 20260820, TEMPLATE_DIR)

    assert first == second


def test_generation_is_deterministic_across_python_hash_seeds():
    script = """
import json
from bilingual_pii.generate import generate_records
records = generate_records('en', 'train', 20, 20260820, 'data/templates')
print(json.dumps([record.to_dict() for record in records], ensure_ascii=False, sort_keys=True))
"""
    outputs = []
    for hash_seed in ("1", "2"):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = hash_seed
        outputs.append(
            subprocess.check_output(
                [sys.executable, "-c", script],
                cwd=Path.cwd(),
                env=environment,
                text=True,
            )
        )

    assert json.loads(outputs[0]) == json.loads(outputs[1])


def test_generated_records_have_valid_spans():
    records = generate_records("ko", "validation", 40, 20260820, TEMPLATE_DIR)

    assert len(records) == 40
    for record in records:
        assert record.language == "ko"
        for entity in record.entities:
            assert 0 <= entity.start < entity.end <= len(record.text)
            assert record.text[entity.start : entity.end] == entity.text


def test_split_families_and_values_do_not_leak():
    train = generate_records("en", "train", 100, 20260820, TEMPLATE_DIR)
    validation = generate_records("en", "validation", 100, 20260820, TEMPLATE_DIR)
    test = generate_records("en", "test", 100, 20260820, TEMPLATE_DIR)

    family_sets = [{record.template_family for record in split} for split in (train, validation, test)]
    value_sets = [
        {entity.text for record in split for entity in record.entities}
        for split in (train, validation, test)
    ]
    text_sets = [{record.text.casefold() for record in split} for split in (train, validation, test)]

    assert not (family_sets[0] & family_sets[1] or family_sets[0] & family_sets[2] or family_sets[1] & family_sets[2])
    assert not (value_sets[0] & value_sets[1] or value_sets[0] & value_sets[2] or value_sets[1] & value_sets[2])
    assert not (text_sets[0] & text_sets[1] or text_sets[0] & text_sets[2] or text_sets[1] & text_sets[2])


def test_mixed_rows_switch_language_inside_one_sentence():
    records = generate_records("mixed", "train", 40, 20260820, TEMPLATE_DIR)
    switched = [record for record in records if any("김" <= char <= "힣" for char in record.text) and any(char.isascii() and char.isalpha() for char in record.text)]

    assert switched
    assert any("email" in record.text.lower() or "이메일" in record.text for record in switched)


def test_near_miss_rows_are_unlabeled():
    records = generate_records("en", "train", 40, 20260820, TEMPLATE_DIR)
    empty = [record for record in records if not record.entities]

    assert len(empty) == 6
    assert any("example.com" in record.text or "order" in record.text.lower() for record in empty)
