"""High-precision structured PII candidates and deterministic overlap merging."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
from typing import Iterable

from .schema import SUPPORTED_TYPES


@dataclass(frozen=True)
class Candidate:
    """A scored candidate span before overlap resolution."""

    start: int
    end: int
    type: str
    score: float = 1.0
    validated: bool = False
    source: str = "model"
    text: str = ""

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError("candidate bounds must satisfy 0 <= start < end")
        if self.type not in SUPPORTED_TYPES:
            raise ValueError(f"unsupported candidate type: {self.type}")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("candidate score must be between 0 and 1")

    @property
    def length(self) -> int:
        return self.end - self.start


_RRN_RE = re.compile(r"(?<![\d-])\d{6}-?\d{7}(?![\d-])")
# The hyphenated 6-7 form is unique to Korean resident numbers; no payment card is
# written that way. Card matching skips it even when the resident checksum fails,
# so a corrupted resident number is never relabelled as a card.
_RRN_SHAPE_RE = re.compile(r"(?<![\d-])\d{6}-\d{7}(?![\d-])")
_CARD_RE = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
# The boundary guards are deliberately ASCII. A Unicode `\w` class would treat the
# Hangul in `minjun@example.com입니다` as part of the address and reject the match,
# and a trailing `.` guard would reject any address ending a sentence.
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._+-])[\w.!#$%&'*+/=?^_`{|}~-]+@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,63}(?![A-Za-z0-9-])(?!\.[A-Za-z0-9])"
)
_KOREAN_PHONE_RES = (
    re.compile(r"(?<!\d)(?:\+82[ -]?10[ -]?\d{4}[ -]?\d{4})(?!\d)"),
    re.compile(r"(?<!\d)(?:0(?:10|11|16|17|18|19)[ -]?\d{3,4}[ -]?\d{4})(?!\d)"),
    re.compile(r"(?<!\d)(?:02[ -]?\d{3,4}[ -]?\d{4})(?!\d)"),
    re.compile(r"(?<!\d)(?:0[3-6]\d[ -]?\d{3,4}[ -]?\d{4})(?!\d)"),
)
_US_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?1[ -.]?)?(?:\([2-9]\d{2}\)|[2-9]\d{2})"
    r"[ -.]\d{3}[ -.]\d{4}(?!\d)"
)
_INTL_PHONE_RE = re.compile(
    r"(?<!\d)\+[2-9]\d{1,2}[ -]\d{2,4}[ -]\d{3,4}[ -]\d{3,4}(?!\d)"
)


def _candidate(match: re.Match[str], type_: str, *, source: str, score: float = 1.0) -> Candidate:
    return Candidate(
        start=match.start(),
        end=match.end(),
        type=type_,
        score=score,
        validated=True,
        source=source,
        text=match.group(),
    )


# Gender digits 1/2 and 5/6 mark a 1900s birth; 3/4 and 7/8 mark a 2000s birth.
_RRN_CENTURY = {"1": 1900, "2": 1900, "3": 2000, "4": 2000, "5": 1900, "6": 1900, "7": 2000, "8": 2000}
RRN_WEIGHTS = (2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5)


def _digits(value: str) -> str:
    return re.sub(r"[ -]", "", value)


def rrn_valid(value: str) -> bool:
    """Return whether a formatted or compact Korean resident number is valid."""
    digits = _digits(value)
    if len(digits) != 13 or not digits.isdigit():
        return False
    century = _RRN_CENTURY.get(digits[6])
    if century is None:
        return False
    try:
        date(century + int(digits[:2]), int(digits[2:4]), int(digits[4:6]))
    except ValueError:
        return False
    check = (11 - sum(int(digit) * weight for digit, weight in zip(digits[:12], RRN_WEIGHTS)) % 11) % 10
    return check == int(digits[12])


def luhn_valid(value: str) -> bool:
    """Return whether a formatted or compact card number satisfies the Luhn check."""
    digits = _digits(value)
    if not 13 <= len(digits) <= 19 or not digits.isdigit():
        return False
    total = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        value = int(digit)
        if index % 2 == parity:
            value = value * 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def find_rrn_candidates(text: str) -> list[Candidate]:
    return [
        _candidate(match, "RRN", source="rrn-rule")
        for match in _RRN_RE.finditer(text)
        if rrn_valid(match.group())
    ]


def find_card_candidates(text: str, excluded: Iterable[Candidate] = ()) -> list[Candidate]:
    """Find Luhn-valid card spans, never reusing a hyphenated resident-number shape."""
    excluded_spans = tuple(excluded)
    rrn_shapes = [(match.start(), match.end()) for match in _RRN_SHAPE_RE.finditer(text)]
    candidates: list[Candidate] = []
    for match in _CARD_RE.finditer(text):
        if any(match.start() < item.end and item.start < match.end() for item in excluded_spans):
            continue
        if any(match.start() < end and start < match.end() for start, end in rrn_shapes):
            continue
        if luhn_valid(match.group()):
            candidates.append(_candidate(match, "CARD", source="card-rule"))
    return candidates


def find_email_candidates(text: str) -> list[Candidate]:
    return [_candidate(match, "EMAIL", source="email-rule") for match in _EMAIL_RE.finditer(text)]


def find_phone_candidates(text: str, excluded: Iterable[Candidate] = ()) -> list[Candidate]:
    excluded_spans = tuple(excluded)
    matches: dict[tuple[int, int], re.Match[str]] = {}
    for pattern in (*_KOREAN_PHONE_RES, _US_PHONE_RE, _INTL_PHONE_RE):
        for match in pattern.finditer(text):
            matches[(match.start(), match.end())] = match
    candidates: list[Candidate] = []
    for match in sorted(matches.values(), key=lambda item: (item.start(), item.end())):
        if any(match.start() < item.end and item.start < match.end() for item in excluded_spans):
            continue
        digits = re.sub(r"\D", "", match.group())
        if 8 <= len(digits) <= 15:
            candidates.append(_candidate(match, "PHONE", source="phone-rule"))
    return candidates


def find_structured_candidates(text: str) -> list[Candidate]:
    """Find validated RRN, card, email, and phone spans in source order."""
    rrns = find_rrn_candidates(text)
    cards = find_card_candidates(text, excluded=rrns)
    structured = [*rrns, *cards]
    structured.extend(find_email_candidates(text))
    structured.extend(find_phone_candidates(text, excluded=structured))
    return merge_candidates(structured)


def _rank(candidate: Candidate) -> tuple[int, float, int, str, int, int]:
    return (
        int(candidate.validated),
        candidate.score,
        candidate.length,
        "".join(chr(255 - ord(char)) for char in candidate.type),
        -candidate.start,
        -candidate.end,
    )


def merge_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    """Return deterministic non-overlapping candidates using the plan tie-breaks."""
    selected: list[Candidate] = []
    for candidate in sorted(candidates, key=_rank, reverse=True):
        if any(candidate.start < item.end and item.start < candidate.end for item in selected):
            continue
        selected.append(candidate)
    return sorted(selected, key=lambda item: (item.start, item.end, item.type))
