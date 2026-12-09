# A/B results

Updated 2026-12-08 01:03. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 0.3119, 0.3124 (mean 0.3122, chance wobble 0.0005)
- counts as better: a mean of two seeds below 0.3102

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict | first letters (vs base) |
|---|---|---|---|---|---|---|---|---|
| alone | - |  | 1 | 0.4431 | 0.4431 | +0.1309 | worse | 1.224 (+0.093) |
| base | thkmem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 32 | 2 | 0.3119 / 0.3124 | 0.3122 | +0.0000 |  | 1.131 |
| related | thkmem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 32 --related 4 --related_bytes 512 | 2 | 0.2946 / 0.2948 | 0.2947 | -0.0175 | **better** | 1.066 (-0.065) |
| closure | thkclo | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 32 --related 4 --related_bytes 512 --lib_path data/think/memory_closure_lib.pt | 2 | 0.2797 / 0.2796 | 0.2797 | -0.0325 | **better** | 1.051 (-0.081) |
| intent | thkmem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 32 --related 4 --related_bytes 512 --intent 0.1 | 2 | 0.2945 / 0.2946 | 0.2945 | -0.0176 | **better** | 1.066 (-0.065) |
