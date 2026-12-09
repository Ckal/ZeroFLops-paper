# A/B results

Updated 2026-12-08 11:19. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 0.7324, 0.7186 (mean 0.7255, chance wobble 0.0138)
- counts as better: a mean of two seeds below 0.6979

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict | first letters (vs base) |
|---|---|---|---|---|---|---|---|---|
| base | - |  | 2 | 0.7324 / 0.7186 | 0.7255 | +0.0000 |  | 1.203 |
| layers8 | - | --layers 8 | 2 | 0.7103 / 0.7089 | 0.7096 | -0.0159 | no difference | 1.179 (-0.024) |
| wide | - | --wide_mlp 2.5 | 1 | 0.7234 | 0.7234 | -0.0021 | no difference | 1.205 (+0.002) |
| grok_wd1 | - | --data data/think2/book_small_train.txt --steps 100000 --dropout 0.0 --weight_decay 1.0 --snapshot_every 5000 | 1 | 0.9202 | 0.9202 | +0.1947 | worse | 1.356 (+0.153) |
| grok_wd01 | - | --data data/think2/book_small_train.txt --steps 100000 --dropout 0.0 --weight_decay 0.1 --snapshot_every 5000 | 1 | 0.9748 | 0.9748 | +0.2493 | worse | 1.381 (+0.178) |
