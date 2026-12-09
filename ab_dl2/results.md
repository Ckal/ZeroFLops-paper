# A/B results

Updated 2026-11-27 18:26. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.5155, 1.5165 (mean 1.5160, chance wobble 0.0010)
- counts as better: a mean of two seeds below 1.5140

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict |
|---|---|---|---|---|---|---|---|
| base | small |  | 2 | 1.5155 / 1.5165 | 1.5160 | +0.0000 |  |
| gatepos | small | --gate_pos 1 | 2 | 1.4832 / 1.4791 | 1.4811 | -0.0349 | **better** |
| senses_pos | small | --senses 1 --gate_pos 1 | 2 | 1.4709 / 1.4730 | 1.4720 | -0.0440 | **better** |
| ema9999 | small | --ema 0.9999 | 1 | 1.5159 | 1.5159 | -0.0001 | no difference |
| born_ema | small | --self_teacher runs/dl_best_s0_best.pt,runs/dl_best_s1_best.pt | 2 | 1.4758 / 1.4775 | 1.4767 | -0.0393 | **better** |
| layers12 | small | --layers 12 | 1 | 1.5254 | 1.5254 | +0.0094 | worse |
| wd1d | small | --wd_skip_1d 1 | 2 | 1.5116 / 1.5099 | 1.5108 | -0.0052 | **better** |
