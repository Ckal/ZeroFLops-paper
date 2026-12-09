# A/B results

Updated 2026-12-08 09:11. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 0.3222, 0.3224 (mean 0.3223, chance wobble 0.0002)
- counts as better: a mean of two seeds below 0.3203

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict | first letters (vs base) |
|---|---|---|---|---|---|---|---|---|
| alone | - |  | 1 | 0.4372 | 0.4372 | +0.1149 | worse | 1.267 (+0.085) |
| base | think2mem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 32 | 2 | 0.3222 / 0.3224 | 0.3223 | +0.0000 |  | 1.181 |
| related | think2mem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 32 --related 4 --related_bytes 512 | 2 | 0.3017 / 0.3019 | 0.3018 | -0.0205 | **better** | 1.123 (-0.058) |
| closure | think2clo | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 32 --related 4 --related_bytes 512 --lib_path data/think2/memory_closure_lib.pt | 2 | 0.3007 / 0.3008 | 0.3008 | -0.0216 | **better** | 1.145 (-0.036) |
| intent | think2mem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 32 --related 4 --related_bytes 512 --intent 0.1 | 2 | 0.3017 / 0.3012 | 0.3014 | -0.0209 | **better** | 1.123 (-0.059) |
