# A/B results

Updated 2026-12-03 03:57. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 0.3087, 0.3071 (mean 0.3079, chance wobble 0.0016)
- counts as better: a mean of two seeds below 0.3047

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict | first letters (vs base) |
|---|---|---|---|---|---|---|---|---|
| alone | - |  | 1 | 0.4062 | 0.4062 | +0.0983 | worse | 1.317 (+0.106) |
| base | thmem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 64 | 2 | 0.3087 / 0.3071 | 0.3079 | +0.0000 |  | 1.211 |
| related | thmem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 64 --related 2 --related_bytes 1024 | 2 | 0.2951 / 0.2950 | 0.2950 | -0.0128 | **better** | 1.152 (-0.059) |
| related4 | thmem | --hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 --inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 64 --related 4 --related_bytes 1024 | 2 | 0.2945 / 0.2946 | 0.2945 | -0.0133 | **better** | 1.153 (-0.057) |
