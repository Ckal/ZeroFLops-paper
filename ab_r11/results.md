# A/B results

Updated 2026-11-27 12:26. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.1425, 1.1432 (mean 1.1429, chance wobble 0.0007)
- counts as better: a mean of two seeds below 1.1409

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict |
|---|---|---|---|---|---|---|---|
| base | word6 |  | 2 | 1.1425 / 1.1432 | 1.1429 | +0.0000 |  |
| outmix | word6 | --out_mix 1 | 2 | 1.1339 / 1.1337 | 1.1338 | -0.0091 | **better** |
| gate678 | word6 | --inject 6,7,8 | 2 | 1.1381 / 1.1403 | 1.1392 | -0.0037 | **better** |
| gate478 | word6 | --inject 4,7,8 | 1 | 1.1555 | 1.1555 | +0.0126 | worse |
| mtp06 | word6 | --mtp_weight 0.6 | 1 | 1.1463 | 1.1463 | +0.0034 | worse |
