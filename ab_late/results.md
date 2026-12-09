# A/B results

Updated 2026-12-04 03:27. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.0428, 1.0429 (mean 1.0429, chance wobble 0.0001)
- counts as better: a mean of two seeds below 1.0409

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict | first letters (vs base) |
|---|---|---|---|---|---|---|---|---|
| base | - |  | 2 | 1.0428 / 1.0429 | 1.0429 | +0.0000 |  | 2.956 |
| intent | - | --intent 0.1 | 1 | 1.0444 | 1.0444 | +0.0015 | no difference | 2.957 (+0.001) |
| intent_feed | - | --intent 0.1 --intent_feed 1 | 1 | 1.0439 | 1.0439 | +0.0010 | no difference | 2.957 (+0.001) |
| doubt | - | --senses 2 | 1 | 1.0420 | 1.0420 | -0.0009 | no difference | 2.955 (-0.001) |
| stack | - | --stack 1 | 1 | 1.0423 | 1.0423 | -0.0006 | no difference | 2.956 (+0.000) |
| age | - | --age 4,8 | 1 | 1.0421 | 1.0421 | -0.0008 | no difference | 2.954 (-0.002) |
| related_age | - | --related 2 --age 4,8 | 2 | 1.0394 / 1.0397 | 1.0396 | -0.0033 | **better** | 2.951 (-0.005) |
| lie2 | - | --mem_lie 0.02 | 1 | 1.0430 | 1.0430 | +0.0001 | no difference | 2.956 (+0.000) |
