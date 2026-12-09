# A/B results

Updated 2026-12-08 02:12. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 0.7209, 0.7096 (mean 0.7152, chance wobble 0.0113)
- counts as better: a mean of two seeds below 0.6926

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict | first letters (vs base) |
|---|---|---|---|---|---|---|---|---|
| base | - |  | 2 | 0.7209 / 0.7096 | 0.7152 | +0.0000 |  | 1.199 |
| layers8 | - | --layers 8 | 2 | 0.7031 / 0.7040 | 0.7035 | -0.0117 | no difference | 1.192 (-0.006) |
| wide | - | --wide_mlp 2.5 | 1 | 0.7143 | 0.7143 | -0.0009 | no difference | 1.203 (+0.004) |
| grok_wd1 | - | --data data/think/book_small_train.txt --steps 100000 --dropout 0.0 --weight_decay 1.0 --snapshot_every 5000 | 1 | 0.9027 | 0.9027 | +0.1875 | worse | 1.355 (+0.156) |
| grok_wd01 | - | --data data/think/book_small_train.txt --steps 100000 --dropout 0.0 --weight_decay 0.1 --snapshot_every 5000 | 1 | 0.9535 | 0.9535 | +0.2383 | worse | 1.393 (+0.194) |
