# Metrics

- Split: `test`
- Device: `cuda`
- Records: 9000

## Overall

| Precision | Recall | F1 | Support |
|---:|---:|---:|---:|
| 0.9997 | 0.9998 | 0.9997 | 17571 |

## By language

| Language | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| en | 0.9997 | 0.9997 | 0.9997 | 5857 |
| ko | 1.0000 | 1.0000 | 1.0000 | 5857 |
| mixed | 0.9993 | 0.9997 | 0.9995 | 5857 |

## By type

| Type | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| PER | 0.9997 | 1.0000 | 0.9999 | 7650 |
| RRN | 1.0000 | 1.0000 | 1.0000 | 2682 |
| PHONE | 1.0000 | 1.0000 | 1.0000 | 1143 |
| EMAIL | 1.0000 | 1.0000 | 1.0000 | 1143 |
| ADDRESS | 1.0000 | 1.0000 | 1.0000 | 1905 |
| CARD | 1.0000 | 1.0000 | 1.0000 | 1143 |
| ORG | 0.9979 | 0.9979 | 0.9979 | 1905 |

## Ablation overall F1

| Pipeline | F1 | Precision | Recall |
|---|---:|---:|---:|
| tagger_only | 0.9780 | 0.9780 | 0.9781 |
| rules_only | 0.5161 | 1.0000 | 0.3478 |
| hybrid | 0.9997 | 0.9997 | 0.9998 |
