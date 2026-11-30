# Problem: a small bilingual (English/Korean) PII model

**Goal:** a small model that finds and redacts personal data (PII) in English and Korean text, including sentences that mix both languages, and runs on-premises. Timebox: about a week. Judgment and rigor over volume; a focused, reproducible result beats an expansive one.

## Model

- Must be fine-tuned or trained; prompting a general-purpose LLM doesn't count. An encoder, or a small decoder with a LoRA adapter, is fine.
- Runs on one consumer GPU with no external API call at inference time. Running without a GPU is a plus.

## Task

For a given text, output the character spans of each PII item plus a redacted version of the text.

Entity types: person name (`PER`), Korean Resident Registration Number (주민등록번호, `RRN`), phone, email, street address, payment card number, and organization (`ORG`).

## Data

Source and/or synthesize the training data yourself; data quality is a large part of the job. Assume the model will be scored on an unseen English and Korean set, so don't tune toward any particular test distribution.

## Build

The pipeline around the model (data prep, training, inference, span-level scoring) runnable end to end from one command.

## Report

- Entity-level span F1 (a hit only if type and exact span boundaries match), reported separately for English and Korean.
- Precision and recall for every entity type individually, not blended into one average.
- The precision/recall trade-off chosen, and why.
- The trained weights or adapter, plus one command to run the model on new text.
- A short design doc (what was built, rationale, limitations, next steps) and a data card (how the dataset was built, English/Korean balance, synthesis method, known failure modes).
- Time invested and any scope cuts.
