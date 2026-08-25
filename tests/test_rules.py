from bilingual_pii.rules import (
    Candidate,
    find_card_candidates,
    find_email_candidates,
    find_phone_candidates,
    find_rrn_candidates,
    find_structured_candidates,
    merge_candidates,
)


def _candidate_texts(candidates):
    return [(item.type, item.text) for item in candidates]


def test_rrn_requires_date_gender_and_checksum():
    valid = "900101-1234568"
    invalid_checksum = "900101-1234567"
    invalid_date = "901332-1234567"
    invalid_gender = "900101-9234567"

    assert _candidate_texts(find_rrn_candidates(f"RRN {valid}.")) == [("RRN", valid)]
    assert find_rrn_candidates(invalid_checksum) == []
    assert find_rrn_candidates(invalid_date) == []
    assert find_rrn_candidates(invalid_gender) == []


def test_card_rule_never_relabels_a_hyphenated_resident_number():
    """A corrupted RRN that happens to pass Luhn must not surface as a CARD."""
    corrupted = "001202-5673174"

    assert find_rrn_candidates(corrupted) == []
    assert find_card_candidates(f"invalid RRN is {corrupted}.") == []
    assert find_structured_candidates(f"Note: invalid RRN is {corrupted}.") == []


def test_rrn_century_follows_the_gender_digit():
    """Gender digit 1 means a 1900s birth, so 1900-02-29 is not a real date."""
    assert not find_rrn_candidates("000229-1000006")
    assert _candidate_texts(find_rrn_candidates("900101-1234568")) == [("RRN", "900101-1234568")]


def test_card_requires_luhn_and_does_not_include_punctuation():
    valid = "4111 1111 1111 1111"
    invalid = "4111 1111 1111 1112"

    assert _candidate_texts(find_card_candidates(f"pay {valid},")) == [("CARD", valid)]
    assert find_card_candidates(invalid) == []


def test_email_requires_dotted_domain_and_stops_before_punctuation():
    candidates = find_email_candidates("Email jane.kim+ops@example.co.kr, then jane@example.")

    assert _candidate_texts(candidates) == [("EMAIL", "jane.kim+ops@example.co.kr")]


def test_email_ends_at_sentence_punctuation_and_at_hangul():
    """The two most common real endings: a sentence period and a Korean particle."""
    period = find_email_candidates("Contact jane@example.com.")
    hangul = find_email_candidates("메일은 jane@example.com입니다.")
    subdomain = find_email_candidates("Mail ops@mail.example.co.kr now")

    assert _candidate_texts(period) == [("EMAIL", "jane@example.com")]
    assert _candidate_texts(hangul) == [("EMAIL", "jane@example.com")]
    assert _candidate_texts(subdomain) == [("EMAIL", "ops@mail.example.co.kr")]


def test_phone_supports_us_and_korean_formats():
    text = "US (415) 555-2671; KR 010-1234-5678; intl +44 20 7946 0958"
    candidates = find_phone_candidates(text)

    assert _candidate_texts(candidates) == [
        ("PHONE", "(415) 555-2671"),
        ("PHONE", "010-1234-5678"),
        ("PHONE", "+44 20 7946 0958"),
    ]


def test_structured_rules_reject_date_and_bare_domain():
    text = "date 2024-01-31, domain example.com, ip 192.168.0.1"

    assert find_structured_candidates(text) == []


def test_phone_does_not_duplicate_valid_rrn_or_card():
    text = "RRN 900101-1234568 card 4111 1111 1111 1111"
    candidates = find_structured_candidates(text)

    assert _candidate_texts(candidates) == [
        ("RRN", "900101-1234568"),
        ("CARD", "4111 1111 1111 1111"),
    ]


def test_merge_overlap_prefers_validated_then_score_then_length_then_type():
    candidates = [
        Candidate(0, 8, "PER", 0.99, validated=False, text="abcdefgh"),
        Candidate(0, 8, "ORG", 0.99, validated=True, text="abcdefgh"),
        Candidate(0, 10, "EMAIL", 0.50, validated=True, text="abcdefghij"),
        Candidate(20, 21, "PER", 0.20, text="x"),
    ]

    merged = merge_candidates(candidates)

    assert [(item.start, item.end, item.type) for item in merged] == [
        (0, 8, "ORG"),
        (20, 21, "PER"),
    ]


def test_merge_is_sorted_and_uses_lexical_type_for_exact_ties():
    candidates = [
        Candidate(8, 10, "PER", 0.8, validated=True, text="yz"),
        Candidate(8, 10, "ORG", 0.8, validated=True, text="yz"),
        Candidate(0, 2, "EMAIL", 0.8, validated=True, text="ab"),
    ]

    merged = merge_candidates(candidates)

    assert [(item.start, item.end, item.type) for item in merged] == [
        (0, 2, "EMAIL"),
        (8, 10, "ORG"),
    ]
