# A/B results

Updated 2026-11-30 18:08. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.1323, 1.1311 (mean 1.1317, chance wobble 0.0012)
- counts as better: a mean of two seeds below 1.1293

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict |
|---|---|---|---|---|---|---|---|
| base | word6 |  | 2 | 1.1323 / 1.1311 | 1.1317 | +0.0000 |  |
| exact20k | w6x20k |  | 1 | 1.1328 | 1.1328 | +0.0011 | no difference |
| longmin1 | w6lm1 |  | 2 | 1.1255 / 1.1246 | 1.1250 | -0.0067 | **better** |
| decay2k | word6 | --cache_decay 2048 | 1 | 1.1333 | 1.1333 | +0.0016 | no difference |
| decay8k | word6 | --cache_decay 8192 | 1 | 1.1307 | 1.1307 | -0.0010 | no difference |
