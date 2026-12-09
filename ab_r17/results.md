# A/B results

Updated 2026-12-07 23:34. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.0762, 1.0752 (mean 1.0757, chance wobble 0.0010)
- counts as better: a mean of two seeds below 1.0737

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict | first letters (vs base) |
|---|---|---|---|---|---|---|---|---|
| base | w6lm1 |  | 2 | 1.0762 / 1.0752 | 1.0757 | +0.0000 |  | 3.030 |
| wide16 | w6lm1 | --wide_mlp 1.6 | 2 | 1.0646 / 1.0627 | 1.0636 | -0.0120 | **better** | 3.012 (-0.018) |
| wide25 | w6lm1 | --wide_mlp 2.5 | 2 | 1.0552 / 1.0543 | 1.0547 | -0.0210 | **better** | 2.999 (-0.031) |
| d640 | w6lm1 | --d 640 --heads 10 | 2 | 1.0657 / 1.0631 | 1.0644 | -0.0113 | **better** | 3.013 (-0.018) |
| anneal | w6lm1 | --intent 0.1 --intent_anneal 0.2,0.4 | 2 | 1.0683 / 1.0674 | 1.0678 | -0.0078 | **better** | 3.021 (-0.010) |
| plat | w6lm1 | --wide_mlp 1.6 --intent 0.1 --intent_anneal 0.2,0.4 --related 2 --related_bytes 2048 --rcache_min 6 --age 4,8 | 2 | 1.0534 / 1.0549 | 1.0541 | -0.0215 | **better** | 2.994 (-0.036) |
| plat_noR | w6lm1 | --wide_mlp 1.6 --intent 0.1 --intent_anneal 0.2,0.4 | 2 | 1.0565 / 1.0557 | 1.0561 | -0.0196 | **better** | 3.002 (-0.029) |
| hist16k | w6lm1 | --doc_hist 16384 | 1 | 1.0750 | 1.0750 | -0.0007 | no difference | 3.032 (+0.002) |
| ctx1024 | w6lm1 | --ctx 1024 --batch 16 --ctx_warmup 64,128,256,512 | 2 | 1.0650 / 1.0629 | 1.0639 | -0.0117 | **better** | 3.006 (-0.024) |
