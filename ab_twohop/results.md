# A/B results

Updated 2026-12-02 15:28. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 0.3083, 0.3075 (mean 0.3079, chance wobble 0.0008)
- counts as better: a mean of two seeds below 0.3059

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict | first letters (vs base) |
|---|---|---|---|---|---|---|---|---|
| alone | - |  | 1 | 0.4061 | 0.4061 | +0.0982 | worse | 1.318 (+0.107) |
| base | thmem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 64 | 2 | 0.3083 / 0.3075 | 0.3079 | +0.0000 |  | 1.211 |
| related | thmem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 64 --related 2 --related_bytes 1024 | 2 | 0.3003 / 0.2991 | 0.2997 | -0.0082 | **better** | 1.171 (-0.040) |
| related4 | thmem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 64 --related 4 --related_bytes 1024 | 2 | 0.3010 / 0.3004 | 0.3007 | -0.0072 | **better** | 1.180 (-0.030) |
