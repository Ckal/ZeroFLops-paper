# ZeroFLops: results for the paper

Built 2026-11-30 08:15 by paper_report.py. Bits per byte on enwik8, lower is better. Loss in nats = bits × 0.693; perplexity per byte = 2^bits.

## Long runs (test set, every byte)

| run | memory | parameters | layers | steps | hours | best val | **test** | test, learning while reading | next byte right | first letters | table entries |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p_e8_alone | none | 38.1M | 12 | 200,000 | 2.9 | 1.1925 | **1.1036** |  | 77.4% | 3.0365 |  |
| p_e8_cache | yes | 38.8M | 12 | 200,000 | 4.1 | 1.0874 | **1.0476** |  | 78.4% | 2.9728 | 82M |
| p_e8b_alone | none | 85.3M | 12 | 250,000 | 8.3 | 1.1442 | **1.0750** | 0.9990 | 78.6% | 2.9936 |  |
| p_e8b_cache | yes | 86.3M | 12 | 250,000 | 10.5 | 1.0659 | **1.0270** | 0.9756 | 79.0% | 2.9332 | 82M |
| p_e8f_alone | none | 38.8M | 12 | 200,000 | 4.0 | 1.1906 | **1.1050** |  | 77.5% | 3.0511 |  |
| p_e8f_cache | yes | 39.5M | 12 | 200,000 | 4.6 | 1.0760 | **1.0334** |  | 78.7% | 2.9391 | 82M |
| p_e8l_cache | yes | 39.5M | 12 | 400,000 | 9.0 | 1.0598 | **1.0176** | 0.9795 | 79.0% | 2.9140 | 82M |
| silver | yes | 27.2M | 8 | 400,000 | 8.6 | 1.0489 | **1.0076** | 0.9740 | 79.2% | 2.8896 | 114M |

Runs without a test number: the test was not scored at the end (score it with `hard_residual_lm.py --mode eval --ckpt runs/<tag>_best.pt --test_file data/enwik8.test --slide_eval --tag <tag>`).

## Published results on the same test set (trained on enwik8 only)

| model | parameters | test | with dynamic evaluation |
|---|---|---|---|
| Transformer (Al-Rfou et al. 2018) | 41M | 1.11 |  |
| Transformer-XL (Dai et al. 2019) | 41M | 1.06 |  |
| Adaptive Span (Sukhbaatar et al. 2019) | 39M | 1.02 |  |
| Transformer-XL | 88M | 1.03 |  |
| Expire-Span (Sukhbaatar et al. 2021) | 38M | 0.99 |  |
| Transformer-LS (Zhu et al. 2021) | 44M | 0.99 |  |
| Feedback Transformer (Fan et al. 2020) | 77M | 0.96 |  |
| Transformer-XL | 277M | 0.99 | 0.94 |

## Learning curves

![learning curves](figures/curves.png)

## A/B rounds (20,000-step tests, validation set)

### ab


Updated 2026-11-25 22:18. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.2001, 1.2028 (mean 1.2014, chance wobble 0.0027)
- counts as better: a mean of two seeds below 1.1960

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict |
|---|---|---|---|---|---|---|---|
| base | tab |  | 2 | 1.2001 / 1.2028 | 1.2014 | +0.0000 |  |
| short10 | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 | 2 | 1.1959 / 1.1956 | 1.1957 | -0.0057 | **better** |
| memfade | tab | --mem_drop 0 --mem_drop_end 0.2 | 1 | 1.2016 | 1.2016 | +0.0002 | no difference |
| memdrop10 | tab | --mem_drop 0.1 | 1 | 1.1989 | 1.1989 | -0.0025 | no difference |
| short_fade | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --mem_drop 0 --mem_drop_end 0.2 | 1 | 1.1993 | 1.1993 | -0.0021 | no difference |
| late_gate | tab | --inject 6 --inject_mode gate | 2 | 1.1959 / 1.1965 | 1.1962 | -0.0052 | no difference |
| short_gate | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 6 --inject_mode gate | 2 | 1.1915 / 1.1893 | 1.1904 | -0.0111 | **better** |
| gate7 | tab | --inject 7 --inject_mode gate | 2 | 1.1920 / 1.1935 | 1.1927 | -0.0087 | **better** |
| score | tab | --scoreboard 64 | 1 | 1.2008 | 1.2008 | -0.0006 | no difference |
| struct | tab | --structure 1 | 1 | 1.2013 | 1.2013 | -0.0001 | no difference |
| senses | tab | --scoreboard 64 --structure 1 | 1 | 1.2042 | 1.2042 | +0.0028 | no difference |
| all_in | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 6 --inject_mode gate --scoreboard 64 --structure 1 | 2 | 1.1907 / 1.1887 | 1.1897 | -0.0117 | **better** |
| short_gate7 | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7 --inject_mode gate | 2 | 1.1885 / 1.1871 | 1.1878 | -0.0136 | **better** |
| out | tab | --inject 8 --inject_mode gate | 2 | 1.1916 / 1.1927 | 1.1922 | -0.0093 | **better** |
| gate7_out | tab | --inject 7,8 --inject_mode gate | 2 | 1.1905 / 1.1920 | 1.1912 | -0.0102 | **better** |
| short_gate7_out | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate | 2 | 1.1879 / 1.1858 | 1.1868 | -0.0146 | **better** |
| short05_gate7 | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.05 --inject 7 --inject_mode gate | 2 | 1.1884 / 1.1880 | 1.1882 | -0.0132 | **better** |
| short_gate7_md10 | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7 --inject_mode gate --mem_drop 0.1 | 2 | 1.1890 / 1.1874 | 1.1882 | -0.0132 | **better** |
| mtp4 | tab | --mtp 4 | 2 | 1.1877 / 1.1924 | 1.1900 | -0.0114 | **better** |
| mtp4_light | tab | --mtp 4 --mtp_weight 0.1 | 2 | 1.1917 / 1.1944 | 1.1930 | -0.0084 | **better** |
| mtp8 | tab | --mtp 8 | 2 | 1.1915 / 1.1952 | 1.1934 | -0.0081 | **better** |
| short_gate7_mtp4 | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7 --inject_mode gate --mtp 4 | 2 | 1.1801 / 1.1798 | 1.1799 | -0.0215 | **better** |
| loop2 | tab | --loop 2:6:2 | 2 | 1.1875 / 1.1886 | 1.1881 | -0.0134 | **better** |
| loop3 | tab | --loop 2:6:3 | 2 | 1.1783 / 1.1813 | 1.1798 | -0.0216 | **better** |
| short_gate7_loop | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7 --inject_mode gate --loop 2:6:2 | 2 | 1.1744 / 1.1731 | 1.1738 | -0.0277 | **better** |
| best | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 | 2 | 1.1785 / 1.1787 | 1.1786 | -0.0228 | **better** |
| best_wide | wide | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 | 2 | 1.1767 / 1.1765 | 1.1766 | -0.0248 | **better** |
| best_rand | rand | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 | 2 | 1.1781 / 1.1776 | 1.1778 | -0.0236 | **better** |
| best_loop2 | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 --loop 2:6:2 | 2 | 1.1622 / 1.1615 | 1.1618 | -0.0396 | **better** |
| best_loop3 | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 --loop 2:6:3 | 2 | 1.1545 / 1.1555 | 1.1550 | -0.0464 | **better** |
| base_30k | tab | --steps 30000 | 2 | 1.1688 / 1.1727 | 1.1707 | -0.0307 | **better** |
| base_40k | tab | --steps 40000 | 2 | 1.1502 / 1.1535 | 1.1519 | -0.0496 | **better** |
| base_ema | tab | --ema 0.999 | 2 | 1.1939 / 1.1972 | 1.1955 | -0.0059 | **better** |
| best_ema | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 --ema 0.999 | 2 | 1.1728 / 1.1746 | 1.1737 | -0.0277 | **better** |
| born_base | tab | --self_teacher runs/ab_base_s0_best.pt,runs/ab_base_s1_best.pt | 2 | 1.1789 / 1.1811 | 1.1800 | -0.0214 | **better** |
| born_best | tab | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1 --inject 7,8 --inject_mode gate --mtp 4 --self_teacher runs/ab_best_s0_best.pt,runs/ab_best_s1_best.pt | 2 | 1.1719 / 1.1715 | 1.1717 | -0.0297 | **better** |

### ab_dl2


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

### ab_dl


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

### ab_r10


Updated 2026-11-26 22:29. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.1722, 1.1734 (mean 1.1728, chance wobble 0.0012)
- counts as better: a mean of two seeds below 1.1704

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict |
|---|---|---|---|---|---|---|---|
| base | wide |  | 2 | 1.1722 / 1.1734 | 1.1728 | +0.0000 |  |
| cache48 | wide | --cache_orders 2,3,4,5,6,8,10,12,16,24,32,48 | 1 | 1.1722 | 1.1722 | -0.0006 | no difference |
| keep16 | wide | --cache_keep 16 | 1 | 1.1733 | 1.1733 | +0.0005 | no difference |
| hist16k | wide | --doc_hist 16384 | 1 | 1.1730 | 1.1730 | +0.0002 | no difference |
| ccache | wide | --class_cache 1 | 2 | 1.1685 / 1.1689 | 1.1687 | -0.0041 | **better** |
| long32 | wlong |  | 1 | 1.1723 | 1.1723 | -0.0005 | no difference |
| order6 | word6 |  | 2 | 1.1706 / 1.1696 | 1.1701 | -0.0027 | **better** |
| senses2 | wide | --senses 1 | 2 | 1.1683 / 1.1676 | 1.1679 | -0.0049 | **better** |
| gatepos | wide | --gate_pos 1 | 2 | 1.1527 / 1.1527 | 1.1527 | -0.0201 | **better** |
| senses_pos | wide | --senses 1 --gate_pos 1 | 2 | 1.1483 / 1.1475 | 1.1479 | -0.0249 | **better** |
| layers12 | wide | --layers 12 | 2 | 1.1575 / 1.1556 | 1.1565 | -0.0163 | **better** |
| loop2 | wide | --loop 2:6:2 | 2 | 1.1566 / 1.1574 | 1.1570 | -0.0158 | **better** |
| steps30k | wide | --steps 30000 | 2 | 1.1464 / 1.1445 | 1.1455 | -0.0273 | **better** |

### ab_r11


Updated 2026-11-27 12:26. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.1425, 1.1432 (mean 1.1429, chance wobble 0.0007)
- counts as better: a mean of two seeds below 1.1409

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict |
|---|---|---|---|---|---|---|---|
| base | word6 |  | 2 | 1.1425 / 1.1432 | 1.1429 | +0.0000 |  |
| outmix | word6 | --out_mix 1 | 2 | 1.1339 / 1.1337 | 1.1338 | -0.0091 | **better** |
| gate678 | word6 | --inject 6,7,8 | 2 | 1.1381 / 1.1403 | 1.1392 | -0.0037 | **better** |
| gate478 | word6 | --inject 4,7,8 | 1 | 1.1555 | 1.1555 | +0.0126 | worse |
| mtp06 | word6 | --mtp_weight 0.6 | 1 | 1.1463 | 1.1463 | +0.0034 | worse |


## Analysis pictures: analysis_silver

![ablation.png](figures/analysis_silver/ablation.png)
![attention.png](figures/analysis_silver/attention.png)
![bucket_A.png](figures/analysis_silver/bucket_A.png)
![bucket_B.png](figures/analysis_silver/bucket_B.png)
![bucket_C.png](figures/analysis_silver/bucket_C.png)
![bucket_D.png](figures/analysis_silver/bucket_D.png)
![bucket_E.png](figures/analysis_silver/bucket_E.png)
![bucket_F.png](figures/analysis_silver/bucket_F.png)
![bucket_G.png](figures/analysis_silver/bucket_G.png)
![bucket_H.png](figures/analysis_silver/bucket_H.png)
![cka.png](figures/analysis_silver/cka.png)
![logit_lens.png](figures/analysis_silver/logit_lens.png)
![repeat.png](figures/analysis_silver/repeat.png)
