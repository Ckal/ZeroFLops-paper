# A/B results

Updated 2026-11-30 14:38. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.1334, 1.1326 (mean 1.1330, chance wobble 0.0008)
- counts as better: a mean of two seeds below 1.1310

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict |
|---|---|---|---|---|---|---|---|
| base | word6 |  | 2 | 1.1334 / 1.1326 | 1.1330 | +0.0000 |  |
| half | word6 | --train_bytes 45000000 | 1 | 1.1465 | 1.1465 | +0.0135 | worse |
| quarter | word6 | --train_bytes 22500000 | 1 | 1.1816 | 1.1816 | +0.0486 | worse |
| tenth | word6 | --train_bytes 9000000 | 1 | 1.2568 | 1.2568 | +0.1238 | worse |
