"""Deterministic synthetic English, Korean, and mixed-language corpus generation."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from faker import Faker

from .rules import RRN_WEIGHTS
from .schema import Entity, Record, SUPPORTED_TYPES, load_jsonl, sha256_path, write_jsonl

PLACEHOLDER_RE = re.compile(r"\{(PER|RRN|PHONE|EMAIL|ADDRESS|CARD|ORG)\}")
SPLIT_TAGS = {"train": "tr", "validation": "va", "test": "te"}
SPLIT_OFFSETS = {"train": 0, "validation": 100_000, "test": 200_000}
LANGUAGE_OFFSETS = {"en": 0, "ko": 300_000, "mixed": 600_000}
LANGUAGE_SEEDS = {"en": 11, "ko": 23, "mixed": 37}
SPLIT_SEEDS = {"train": 101, "validation": 211, "test": 307}
SPLIT_FAMILY_RANGES = {
    "train": range(0, 12),
    "validation": range(12, 16),
    "test": range(16, 20),
}
DEFAULT_COUNTS = {
    "train": {"en": 24000, "ko": 24000, "mixed": 24000},
    "validation": {"en": 3000, "ko": 3000, "mixed": 3000},
    "test": {"en": 3000, "ko": 3000, "mixed": 3000},
}


@dataclass(frozen=True)
class Template:
    family: str
    density: int
    pattern: str

    @property
    def types(self) -> tuple[str, ...]:
        return tuple(match.group(1) for match in PLACEHOLDER_RE.finditer(self.pattern))


def _config_value(config: dict | str | Path) -> dict:
    if isinstance(config, (str, Path)):
        return json.loads(Path(config).read_text(encoding="utf-8"))
    return config


def load_templates(template_dir: str | Path) -> dict[str, list[Template]]:
    root = Path(template_dir)
    result: dict[str, list[Template]] = {}
    for language in ("en", "ko", "mixed"):
        values = json.loads((root / f"{language}.json").read_text(encoding="utf-8"))
        templates = [
            Template(
                family=str(value["family"]),
                density=int(value["density"]),
                pattern=str(value["pattern"]),
            )
            for value in values
        ]
        if len(templates) != 20:
            raise ValueError(f"{language} must define exactly 20 template families")
        if len({template.family for template in templates}) != 20:
            raise ValueError(f"{language} template families must be unique")
        for template in templates:
            if len(template.types) != template.density:
                raise ValueError(
                    f"{template.family} declares density {template.density} but has {len(template.types)} slots"
                )
        result[language] = templates
    return result


def _luhn_check_digit(base: str) -> str:
    total = 0
    for index, digit in enumerate(reversed(base)):
        number = int(digit)
        if index % 2 == 0:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return str((-total) % 10)


def generate_card(ordinal: int, style: str = "plain") -> str:
    if ordinal < 0:
        raise ValueError("ordinal must be non-negative")
    base = f"4{(ordinal * 7919 + 31415926535897) % 10**14:014d}"
    raw = base + _luhn_check_digit(base)
    if style == "plain":
        return raw
    if style == "spaces":
        return " ".join(raw[index : index + 4] for index in range(0, len(raw), 4))
    if style == "hyphens":
        return "-".join(raw[index : index + 4] for index in range(0, len(raw), 4))
    raise ValueError(f"unsupported card style: {style}")


def _area_code(index: int) -> int:
    """Return the index-th assignable NANP area code, skipping N11 service codes."""
    hundreds, rest = divmod(index, 99)
    if hundreds > 7:
        raise ValueError("ordinal exceeds the assignable area-code space")
    return (2 + hundreds) * 100 + rest + (1 if rest >= 11 else 0)


def generate_us_phone(ordinal: int) -> str:
    """Return a NANP number using the 555 exchange reserved for fictional use.

    The shape is `+1 NPA-555-XXXX`: a three-digit area code, a three-digit
    exchange, and a four-digit line, which is what real North American numbers
    and the `PHONE` validator both expect.
    """
    if ordinal < 0:
        raise ValueError("ordinal must be non-negative")
    block, line = divmod(ordinal, 10_000)
    return f"+1 {_area_code(block)}-555-{line:04d}"


def generate_kr_phone(ordinal: int) -> str:
    """Return a Korean mobile number in the standard `010-XXXX-XXXX` shape."""
    if ordinal < 0:
        raise ValueError("ordinal must be non-negative")
    return f"010-{1000 + ordinal % 9000:04d}-{ordinal // 9000:04d}"


def _rrn_digits(ordinal: int) -> str:
    if ordinal < 0:
        raise ValueError("ordinal must be non-negative")
    year = 1980 + (ordinal % 40)
    month = 1 + ((ordinal // 40) % 12)
    day = 1 + ((ordinal // 480) % 28)
    gender = 1 + (ordinal % 8)
    suffix = (ordinal * 7919 + 123457) % 100_000
    first_twelve = date(year, month, day).strftime("%y%m%d") + str(gender) + f"{suffix:05d}"
    check = (11 - sum(int(digit) * weight for digit, weight in zip(first_twelve, RRN_WEIGHTS)) % 11) % 10
    return first_twelve + str(check)


def generate_rrn(ordinal: int, compact: bool = False) -> str:
    digits = _rrn_digits(ordinal)
    return digits if compact else f"{digits[:6]}-{digits[6:]}"




class _ValueFactory:
    def __init__(self, language: str, split: str, ordinal: int, faker: Faker) -> None:
        self.language = language
        self.split = split
        self.ordinal = ordinal
        self.faker = faker
        self.language_tag = {"en": "en", "ko": "ko", "mixed": "mix"}[language]
        self.split_tag = SPLIT_TAGS[split]
        self.unique_ordinal = ordinal + SPLIT_OFFSETS[split] + LANGUAGE_OFFSETS[language]

    def value(self, entity_type: str) -> str:
        serial = f"{self.language_tag}{self.split_tag}{self.ordinal:05d}"
        if entity_type == "PER":
            return f"{self.faker.name().replace(chr(10), ' ')} {serial}"
        if entity_type == "ORG":
            return f"{self.faker.company().replace(chr(10), ' ')} {serial}"
        if entity_type == "ADDRESS":
            address = self.faker.address().replace(chr(10), ", ").strip()
            return f"{address} {serial}"
        if entity_type == "EMAIL":
            return f"user.{serial}@example.com"
        if entity_type == "PHONE":
            if self.language == "en":
                return generate_us_phone(self.unique_ordinal)
            return generate_kr_phone(self.unique_ordinal)
        if entity_type == "RRN":
            return generate_rrn(self.unique_ordinal)
        if entity_type == "CARD":
            return generate_card(self.unique_ordinal, style=("spaces", "hyphens", "plain")[self.ordinal % 3])
        raise ValueError(f"Unsupported generated type: {entity_type}")


def _render_template(template: Template, factory: _ValueFactory) -> tuple[str, tuple[Entity, ...]]:
    pieces: list[str] = []
    entities: list[Entity] = []
    cursor = 0
    for match in PLACEHOLDER_RE.finditer(template.pattern):
        literal = template.pattern[cursor : match.start()]
        pieces.append(literal)
        value = unicodedata.normalize("NFC", factory.value(match.group(1)))
        start = sum(len(piece) for piece in pieces)
        pieces.append(value)
        entities.append(Entity(start, start + len(value), match.group(1), value))
        cursor = match.end()
    pieces.append(template.pattern[cursor:])
    return "".join(pieces), tuple(entities)


def _negative_text(language: str, split: str, ordinal: int) -> str:
    tag = SPLIT_TAGS[split]
    case = f"{tag}-{ordinal:05d}"
    kind = ordinal % 7
    if language == "ko":
        prefix = f"사례 {case} 확인 메모"
        near_misses = (
            f"{prefix}: 일정은 2026-08-{(ordinal % 28) + 1:02d}입니다.",
            f"{prefix}: 주문 번호 ORD-{tag}-{ordinal:05d}입니다.",
            f"{prefix}: 잘못된 주민번호 {generate_rrn(ordinal)[:-1]}{(int(generate_rrn(ordinal)[-1]) + 1) % 10}입니다.",
            f"{prefix}: 잘못된 카드 {generate_card(ordinal)[:-1]}{(int(generate_card(ordinal)[-1]) + 1) % 10}입니다.",
            f"{prefix}: 참고 사이트 example.com입니다.",
            f"{prefix}: 서버 주소 192.168.0.{ordinal % 255}입니다.",
            f"{prefix}: 일반 명사 organization을 확인했습니다.",
        )
    elif language == "mixed":
        near_misses = (
            f"Note {case}: meeting date는 2026-08-{(ordinal % 28) + 1:02d}입니다.",
            f"Note {case}: order ID는 ORD-{tag}-{ordinal:05d}입니다.",
            f"Note {case}: invalid RRN은 {generate_rrn(ordinal)[:-1]}{(int(generate_rrn(ordinal)[-1]) + 1) % 10}입니다.",
            f"Note {case}: invalid card는 {generate_card(ordinal)[:-1]}{(int(generate_card(ordinal)[-1]) + 1) % 10}입니다.",
            f"Note {case}: bare domain은 example.com입니다.",
            f"Note {case}: server IP는 192.168.0.{ordinal % 255}입니다.",
            f"Note {case}: organization은 일반 명사입니다.",
        )
    else:
        near_misses = (
            f"Note {case}: the meeting date is 2026-08-{(ordinal % 28) + 1:02d}.",
            f"Note {case}: order ID is ORD-{tag}-{ordinal:05d}.",
            f"Note {case}: invalid RRN is {generate_rrn(ordinal)[:-1]}{(int(generate_rrn(ordinal)[-1]) + 1) % 10}.",
            f"Note {case}: invalid card is {generate_card(ordinal)[:-1]}{(int(generate_card(ordinal)[-1]) + 1) % 10}.",
            f"Note {case}: the bare domain is example.com.",
            f"Note {case}: server IP is 192.168.0.{ordinal % 255}.",
            f"Note {case}: organization is a common noun here.",
        )
    return near_misses[kind]


def _density_for_rank(rank: int) -> int:
    slot = rank % 20
    if slot < 5:
        return 1
    if slot < 12:
        return 2
    if slot < 17:
        return 3
    return 4


def _pick_template(templates: list[Template], split: str, row_index: int, density: int) -> Template:
    allowed = [templates[index] for index in SPLIT_FAMILY_RANGES[split] if templates[index].density == density]
    if not allowed:
        raise ValueError(f"no density-{density} template available for {split}")
    return allowed[row_index % len(allowed)]


def generate_records(
    language: str,
    split: str,
    count: int,
    seed: int,
    template_dir: str | Path,
) -> list[Record]:
    if language not in ("en", "ko", "mixed"):
        raise ValueError(f"unsupported language: {language}")
    if split not in SPLIT_FAMILY_RANGES:
        raise ValueError(f"unsupported split: {split}")
    if count < 0 or count % 20:
        raise ValueError("count must be a non-negative multiple of 20")

    templates = load_templates(template_dir)[language]
    faker_locale = "en_US" if language == "en" else "ko_KR"
    faker = Faker(faker_locale)
    faker.seed_instance(seed + LANGUAGE_SEEDS[language] + SPLIT_SEEDS[split])
    records: list[Record] = []
    pii_rank = 0
    for row_index in range(count):
        no_pii = row_index % 20 < 3
        if no_pii:
            family_index = list(SPLIT_FAMILY_RANGES[split])[row_index % len(SPLIT_FAMILY_RANGES[split])]
            template = templates[family_index]
            text = _negative_text(language, split, row_index)
            entities: tuple[Entity, ...] = ()
        else:
            density = _density_for_rank(pii_rank)
            template = _pick_template(templates, split, row_index, density)
            factory = _ValueFactory(language, split, row_index, faker)
            text, entities = _render_template(template, factory)
            pii_rank += 1
        records.append(
            Record(
                id=f"{language}-{split}-{row_index + 1:06d}",
                language=language,
                text=unicodedata.normalize("NFC", text),
                entities=entities,
                source="synthetic",
                template_family=template.family,
                seed=seed,
            )
        )
    return records


def generate_dataset(config: dict | str | Path, output_dir: str | Path | None = None) -> dict:
    values = _config_value(config)
    data_config = values["data"]
    root = Path(output_dir or data_config["processed_dir"])
    template_dir = data_config.get("template_dir", "data/templates")
    seed = int(data_config["seed"])
    split_counts = {
        "train": data_config.get("train_counts", DEFAULT_COUNTS["train"]),
        "validation": data_config.get("validation_counts", DEFAULT_COUNTS["validation"]),
        "test": data_config.get("test_counts", DEFAULT_COUNTS["test"]),
    }
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {"seed": seed, "splits": {}, "files": {}}
    for split, counts in split_counts.items():
        records: list[Record] = []
        for language in ("en", "ko", "mixed"):
            records.extend(generate_records(language, split, int(counts[language]), seed, template_dir))
        path = root / f"{split}.jsonl"
        write_jsonl(path, records)
        manifest["splits"][split] = {
            "rows": len(records),
            "language_counts": dict(Counter(record.language for record in records)),
            "type_counts": dict(Counter(entity.type for record in records for entity in record.entities)),
        }
        # Name only: an absolute path would go stale as soon as the project moves.
        manifest["files"][split] = {"path": path.name, "sha256": sha256_path(path)}
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def split_counts(config: dict | str | Path) -> dict[str, dict[str, int]]:
    """Return the per-split, per-language row counts the config asks for."""
    data_config = _config_value(config)["data"]
    return {
        split: {
            language: int(count)
            for language, count in data_config.get(f"{split}_counts", DEFAULT_COUNTS[split]).items()
        }
        for split in ("train", "validation", "test")
    }


def validate_dataset(data_dir: str | Path, expected_counts: dict[str, dict[str, int]] | None = None) -> dict:
    root = Path(data_dir)
    counts = expected_counts or DEFAULT_COUNTS
    split_records = {split: load_jsonl(root / f"{split}.jsonl") for split in ("train", "validation", "test")}
    violations: list[str] = []
    family_by_split: dict[str, set[str]] = {}
    values_by_split: dict[str, set[str]] = {}
    texts_by_split: dict[str, set[str]] = {}
    summary: dict[str, object] = {}
    for split, records in split_records.items():
        expected = counts[split]
        language_counts = Counter(record.language for record in records)
        if len(records) != sum(expected.values()):
            violations.append(f"{split}: expected {sum(expected.values())} rows, got {len(records)}")
        for language, count in expected.items():
            if language_counts[language] != count:
                violations.append(f"{split}: expected {count} {language} rows, got {language_counts[language]}")
        family_by_split[split] = {record.template_family for record in records}
        values_by_split[split] = {entity.text for record in records for entity in record.entities}
        texts_by_split[split] = {
            unicodedata.normalize("NFC", record.text).casefold() for record in records
        }
        type_counts = Counter(entity.type for record in records for entity in record.entities)
        summary[split] = {
            "rows": len(records),
            "language_counts": dict(language_counts),
            "type_counts": dict(type_counts),
            "empty_rows": sum(not record.entities for record in records),
        }
        if split == "train":
            # Every type must stay well represented, whatever train size the config asks for.
            minimum = sum(expected.values()) // 9
            for entity_type in SUPPORTED_TYPES:
                if type_counts[entity_type] < minimum:
                    violations.append(
                        f"train: {entity_type} has only {type_counts[entity_type]} occurrences, expected {minimum}"
                    )
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if family_by_split[left] & family_by_split[right]:
            violations.append(f"template family leakage: {left}/{right}")
        if values_by_split[left] & values_by_split[right]:
            violations.append(f"value leakage: {left}/{right}")
        if texts_by_split[left] & texts_by_split[right]:
            violations.append(f"normalized text leakage: {left}/{right}")
    result = {"summary": summary, "violations": violations}
    if violations:
        raise ValueError(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def audit_dataset(
    data_dir: str | Path,
    output_path: str | Path,
    sample_per_language: int = 30,
    seed: int = 20260820,
) -> int:
    records = [record for split in ("train", "validation", "test") for record in load_jsonl(Path(data_dir) / f"{split}.jsonl")]
    by_language: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_language[record.language].append(record)
    rng = random.Random(seed)
    selected: list[Record] = []
    for language in ("en", "ko", "mixed"):
        if len(by_language[language]) < sample_per_language:
            raise ValueError(f"not enough {language} records for audit")
        selected.extend(rng.sample(by_language[language], sample_per_language))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in selected:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    return len(selected)
