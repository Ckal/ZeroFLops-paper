# A/B results

Updated 2026-12-06 00:14. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.1255, 1.1240 (mean 1.1248, chance wobble 0.0015)
- counts as better: a mean of two seeds below 1.1218

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict | first letters (vs base) |
|---|---|---|---|---|---|---|---|---|
| base | w6lm1 | --snapshot_every 2000 | 2 | 1.1255 / 1.1240 | 1.1248 | +0.0000 |  | 3.113 |
| base25k | w6lm1 | --steps 25000 | 2 | 1.1129 / 1.1115 | 1.1122 | -0.0126 | **better** | 3.093 (-0.020) |
| ra_links1 | w6lm1 | --related 2 --age 4,8 --related_links 0.1 | 2 | 1.1214 / 1.1207 | 1.1210 | -0.0037 | **better** | 3.104 (-0.009) |
| ra_links3 | w6lm1 | --related 2 --age 4,8 --related_links 0.3 | 2 | 1.1222 / 1.1213 | 1.1218 | -0.0030 | **better** | 3.104 (-0.009) |
| ra_fast | w6lm1 | --related 2 --age 4,8 --rcache_min 6 | 2 | 1.1215 / 1.1218 | 1.1216 | -0.0031 | **better** | 3.102 (-0.011) |
| ra_rb2048 | w6lm1 | --related 2 --related_bytes 2048 --age 4,8 | 2 | 1.1221 / 1.1214 | 1.1218 | -0.0030 | **better** | 3.104 (-0.009) |
| ra_wordend | w6lm1 | --related 2 --age 4,8 --wordend 0.1 | 2 | 1.1226 / 1.1215 | 1.1220 | -0.0027 | no difference | 3.106 (-0.007) |
| ira_anneal | w6lm1 | --intent 0.1 --related 2 --age 4,8 --intent_anneal 0.2,0.4 --snapshot_every 2000 | 2 | 1.1139 / 1.1127 | 1.1133 | -0.0115 | **better** | 3.094 (-0.019) |
| ira_wordend | w6lm1 | --intent 0.1 --wordend 0.1 --related 2 --age 4,8 | 2 | 1.1183 / 1.1165 | 1.1174 | -0.0074 | **better** | 3.099 (-0.014) |
| ira_ask | w6lm1 | --intent 0.1 --ask 1 --related 2 --age 4,8 --snapshot_every 2000 | 2 | 1.1144 / 1.1138 | 1.1141 | -0.0107 | **better** | 3.095 (-0.018) |
| ra_wide26 | w6lm1 | --related 2 --age 4,8 --wide_mlp 2 --wide_layers 2-6 | 2 | 1.1104 / 1.1116 | 1.1110 | -0.0138 | **better** | 3.090 (-0.023) |
| ra_wide_all | w6lm1 | --related 2 --age 4,8 --wide_mlp 1.6 | 2 | 1.1093 / 1.1097 | 1.1095 | -0.0153 | **better** | 3.086 (-0.027) |
