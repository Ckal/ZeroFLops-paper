# A/B results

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
