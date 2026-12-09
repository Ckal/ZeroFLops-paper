# A/B results

Updated 2026-11-27 08:18. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.6267, 1.6261 (mean 1.6264, chance wobble 0.0006)
- counts as better: a mean of two seeds below 1.6244

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict |
|---|---|---|---|---|---|---|---|
| base | small |  | 2 | 1.6267 / 1.6261 | 1.6264 | +0.0000 |  |
| base_40k | small | --steps 40000 | 2 | 1.6243 / 1.6261 | 1.6252 | -0.0012 | no difference |
| best | small | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 | 2 | 1.5522 / 1.5655 | 1.5589 | -0.0675 | **better** |
| best_ema | small | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 --ema 0.999 | 2 | 1.5143 / 1.5154 | 1.5149 | -0.1116 | **better** |
| best_loop2 | small | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 --loop 2:6:2 | 2 | 1.5714 / 1.5758 | 1.5736 | -0.0528 | **better** |
| born_best | small | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 --self_teacher runs/dl_best_s0_best.pt,runs/dl_best_s1_best.pt | 2 | 1.4886 / 1.4927 | 1.4907 | -0.1358 | **better** |
