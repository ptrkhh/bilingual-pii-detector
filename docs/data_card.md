# Data card

## Purpose and scope

This corpus trains and evaluates exact-span detection for seven types:
`PER`, `RRN`, `PHONE`, `EMAIL`, `ADDRESS`, `CARD`, and `ORG`, across English,
Korean, and code-switched text. It is a synthetic benchmark, not a source of
real customer records and not a claim of production privacy protection.

## Sources and licenses

- Names, companies, and addresses use Faker `en_US` and `ko_KR` providers.
  Faker is distributed under the MIT license.
- Phones, emails, RRNs, and cards are built by local code, not by Faker, so
  every value stays inside a reserved or checksum-controlled space:
  - Emails use the RFC 2606 reserved domain `example.com`.
  - English phones use the North American `+1 NPA-555-XXXX` form, whose `555`
    exchange is reserved for fictional numbers. Korean phones use `010-XXXX-XXXX`.
  - RRNs carry a valid birth date, a gender digit consistent with its century,
    and a valid check digit. Cards are Luhn-valid.
  They are not copied from real identifiers.
- The tagger starts from the pinned
  [mBERT checkpoint](https://huggingface.co/google-bert/bert-base-multilingual-cased/tree/3f076fdb1ab68d5b2880cb87a0886f315b8146f8),
  revision `3f076fdb1ab68d5b2880cb87a0886f315b8146f8`. Its upstream license and
  model-card terms remain applicable to the bundled weights.

No private, customer, production, or scraped personal data is used.

## Construction

The generator is deterministic from the config seed and writes JSONL records
with `id`, `language`, `text`, `entities`, `source`, `template_family`, and
`seed`. Every entity stores `start`, `end`, `type`, and the exact source
substring. Text is NFC, and offsets are end-exclusive Python code-point
indices, including Hangul and text after emoji.

There are 20 template families in each of `en`, `ko`, and `mixed`. Families
and generated value pools are isolated across train, validation, and test.
Four families are held out for validation and four for test. Mixed records
contain Korean and Latin text rather than being a relabeling of monolingual
rows.

## Counts and balance

| Split | Rows | English | Korean | Mixed | No-PII rows |
|---|---:|---:|---:|---:|---:|
| Train | 72,000 | 24,000 | 24,000 | 24,000 | 10,800 |
| Validation | 9,000 | 3,000 | 3,000 | 3,000 | 1,350 |
| Test | 9,000 | 3,000 | 3,000 | 3,000 | 1,350 |

Among rows that carry PII, density is 25% one entity, 35% two, 25% three, and
15% four. A further 15% of every split carries no PII at all. Every one of
those no-PII rows is a near miss: dates, order IDs, RRNs with a corrupted check
digit, card numbers with a corrupted Luhn digit, bare domains, IP addresses, or
`organization` used as a common noun. They rotate in a fixed cycle, so each
form appears in every split.

The generated file hashes currently recorded by the data manifest are:

- `train.jsonl`: `7d1a697826eea0e40c4ef2ce022eaacbb16812a8acd8be18e079d65aab91f7cb`
- `validation.jsonl`: `b476094a93a0c947ccb07538cf319f83f74c8f4f3234af01cc83b5ce22e091fc`
- `test.jsonl`: `04e713b516ebd95ab7081cd720f265cecde392901f040b4c830ba46ed692fa93`

## Labels and processing

The token task uses 15 labels: `O` plus `B-` and `I-` for each supported type.
Fast-tokenizer offset mappings drive alignment. Special and padding tokens are
ignored with `-100`; overflow windows use max length 256 and stride 64.

The primary score is exact `(record_id, start, end, type)` matching. Reports
include overall, language, and type precision/recall/F1. Thresholds are chosen
on validation only by exact-span F2 with a 0.90 precision floor; they are
written before test evaluation.

## Audit and safety

The exported audit sample contains 90 records: 30 per language in
`reports/data_audit.jsonl`. Corrections must be made in generator code
and regenerated, never hand-edited in JSONL.

Known limitations include Faker/provider distribution bias, synthetic grammar
being narrower than real messages, Korean address/name variation, checksum
rules not proving an identifier is real, and model failures on unseen formats,
OCR noise, obfuscation, or long context. Redaction output should therefore be
treated as a detection aid, not a complete privacy guarantee.

Two structural properties of this corpus bound how far its scores generalise:

- Every `PER`, `ORG`, and `ADDRESS` value ends with a deterministic
  `{language}{split}{ordinal}` serial, and every email local part contains one.
  The serial is what guarantees values never repeat across splits, but it also
  makes entity boundaries easier to find here than in real text.
- Held-out families are narrow by construction. Each language contributes 12
  template families to train and only 4 each to validation and test, so the
  evaluation splits exercise 4 sentence patterns per language plus the 7
  negative forms. Scores measure exact-span behaviour on unseen families and
  unseen values, not robustness to unseen phrasing at large.

`tests/test_generate.py` asserts that every generated `RRN`, `PHONE`,
`EMAIL`, and `CARD` value is recoverable by its validator, so the corpus cannot
drift into a format the deterministic rules reject.
