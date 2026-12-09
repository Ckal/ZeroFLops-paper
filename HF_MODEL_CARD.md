---
license: mit
tags:
  - language-modeling
  - character-level
  - enwik8
  - count-tables
  - document-memory
  - dynamic-evaluation
---

# ZeroFLops enwik8 language models

Checkpoints from the hard-residual LM research line of the ZeroFLops project.
The code that produced and evaluates these checkpoints lives in the
companion GitHub repository: **[Ckal/ZeroFLops-paper](https://github.com/Ckal/ZeroFLops-paper)**.

## What this model is

A character-level language model over enwik8. Two parts:

1. **A dense residual transformer** (86.3 M parameters for `e8b_cache`) that
   produces the output distribution in the normal way.
2. **A hard table** — a count table over byte contexts, words and the current
   document, holding **81,785,402 integer entries**. It is built by counting,
   not by floating-point arithmetic.

The table is *not* the output. These checkpoints were trained with
`--hard_feature`, which means each expert's byte-prediction distribution and
its evidence counters are fed to the transformer as **extra input dimensions**:
256 logit values for each of the 5 experts, plus 23 statistics — 1303 extra
dimensions added alongside the token embedding. The transformer then learns how
much to trust each expert.

> **Naming caveat.** The table mechanism is the "zero FLOPs" idea *for the
> lookup side*: the memory is integer counting, so no matrix multiply is spent
> on it. The published checkpoints are **not** zero-FLOP models overall — they
> still run a full float transformer. A separate table-only mode (`--mode hard`)
> exists for the pure-counting configuration.

### The 5 experts

| expert | what it counts |
|---|---|
| `ngram_o2` | 2-byte contexts |
| `ngram` | the main expert — mid-length byte contexts |
| `ngram_long` | long contexts (8, 12, 16 bytes) |
| `word` | lowercase word tokens |
| `cache` | bytes seen so far in the current document |

## Files

### Round 10–17 line (the hard-residual LM run series)

| file | what it is | size | sha256 |
|---|---|---|---|
| `enwik8_gold_best.pt` | **gold** — the round-10 baseline this line grew out of. 27.2 M params, 8 layers, d=512, ctx=512, 800k steps, val **1.0347** | 109 MB | `8a86371854487d3cda490503f1834c90ac209839838bffe66559a1897a689b65` |
| `enwik8_silver_best.pt` | **silver** — same shape as gold but trained against the `ab_word6` table (400k steps, val 1.0489) | 109 MB | `314ffd92420c1cf234b3bf52bc1b175be88ed52c9611e222f07e1b39d4c71786` |
| `enwik8_gold_table_ab_w6lm1_hard.pt` | the **hard table** used by gold, platinum and the r17 runs (w6lm1 configuration) | 3.96 GB | `4102b773967d67c44550339906a6a75427fb33b169fd2b91f1c734595d6bb208` |
| `enwik8_gold_library_ab_w6lm1_hard_lib.pt` | the **related-articles library** that goes with the w6lm1 table (used by the platinum / r17 `plat` configuration) | 90 MB | `99eae166b0171356811b355418ab45f82cb4e09478d50aafe09eb6f6d2d5f83f` |

`enwik8_gold_best.pt` stores `hard_path = ab_w6lm1_hard.pt` and resolves it
relative to the checkpoint's own directory. Download
`enwik8_gold_table_ab_w6lm1_hard.pt` **into the same folder** and rename it to
`ab_w6lm1_hard.pt`, or repoint `ck["hard_path"]` at wherever you put it.

### r17 — the ablation that produced the platinum recipe

The 60k-step ablation checkpoints (seed 0) from round 17. Small enough to load
and compare directly.

| file | what it is | size | sha256 |
|---|---|---|---|
| `r17/r17_base_s0_best.pt` | base — 27.2 M, no wide MLP, no related articles. val **1.0762** | 109 MB | `16e057315896fcb55fff8de049aa70db9fa34b5789cc12769638e7c4e83f918d` |
| `r17/r17_wide25_s0_best.pt` | `--wide_mlp 2.5` — 52.4 M. val **1.0552** | 209 MB | `df9e0fa8a1a8ceb6188a441d4ef81559f3611105cdfb4ef21d9d9427aaf118c6` |
| `r17/r17_plat_s0_best.pt` | the full platinum recipe — 37.7 M, wide MLP 1.6 + intent annealing + related articles + age channel. val **1.0534** | 151 MB | `96bab6c80c39c13d14024ffd402f0edc111c445bb98b2bba0ce8d2e9960456ec` |

### The two-hop world

`twohop/` holds the synthetic two-hop benchmark: 12,000 people, 600 cities, 60
countries. A fact lives only in the memory; answering it takes two hops
(person → city → country). The corpora are deterministic — `twohop.py make
--seed 0` reproduces them byte for byte.

| file | what it is | size | sha256 |
|---|---|---|---|
| `twohop/th2_alone_s0_best.pt` | two-hop model with **no memory and no tables** — the baseline the others are measured against (val 0.4062) | 14 MB | `d036552df25048af5fb3c6a09461b9f9b54f146bf0aef80addb0e2005a81bd22` |
| `twohop/th2_base_s0_best.pt` | two-hop model, no related-article library | 15 MB | `7c25607202ca2d7aa6fc9f40995646368463940f4fd56232f3479563bdb7f89e` |
| `twohop/th2_related_s0_best.pt` | two-hop model **with** the related-article library | 15 MB | `b927ef86eae340ac494c0c08995a1e95d94f483c2705cf1856c93677c58d98d0` |
| `twohop/th2_related4_s0_best.pt` | two-hop model with 4 related articles per entity | 15 MB | `2e662224caa05aab847d0342dbd43e074df85c14a1f11dcce9c60e3d44148ab2` |
| `twohop/ab_thmem_hard.pt` | the two-hop hard table | 42 MB | `714e390dbe0ae18d88e3bf12282be40906263bf910d84f7f3536e7efbb03853b` |
| `twohop/memory_lib.pt` | the two-hop related-article library | 1 MB | `77718300d047543ae69db84699ccc56e302ae0bf98d14705491321d4f10455f4` |
| `twohop/memory.txt` | the facts themselves | 1.3 MB | — |
| `twohop/test.json` | the two-hop test set | 0.4 MB | — |
| `twohop/test.txt` | the two-hop test text | 2.6 MB | — |

### The think world

`think/` holds the think-world models — one level deeper than two-hop, with h1
through h4 chains over a synthetic book, plus the redirect and edit variants.

| file | what it is | size | sha256 |
|---|---|---|---|
| `think/thm_base_s0_best.pt` | think-world base model | 15 MB | `f1535f3f1ece563127eac86598dd8466d587816710960e7895e91af8a0e09482` |
| `think/think2m_related_s0_best.pt` | think-world with the related-article library | 15 MB | `27e12e875d99b2464969446ce4f15086a135bfcb69215c10765a890bbf7c0e5e` |
| `think/think2b_base_s0_best.pt` | think-world, base configuration | 14 MB | `417cfb9de644f25cc1b5f38ca4c528c18346399882bfadaf3ccac769e8be3eb6` |

### Earlier published checkpoints (round 1–9)

| file | what it is | size | sha256 |
|---|---|---|---|
| `enwik8_e8b_cache_best.pt` | e8b_cache — the strongest dynamic-evaluation model (val 1.0463, dynamic **0.9756**) | 345 MB | `f916c445e448f07478de8d31e3bc707898a0675dfec44f947a17127ae50f594c` |
| `enwik8_e8l_cache_best.pt` | e8l_cache — the longest-trained model (400k steps, val 1.0350) | 158 MB | `8f51f30dbdf5a43f82e7d2d686edd4127434ec878b984381a2662d76ab0cc636` |
| `enwik8_e8b_alone_best.pt` | e8b_alone — the **no-memory** baseline (85.3M, test 1.0750, dynamic 0.9990). Needs no table file, so it stands alone | 341 MB | `ea92db1d8554e0534daf24998dcf162aec1aa37227fa8f8771f5d44b59bccf54` |
| `p_e8_tab_hard.pt` | the hard table (5 experts, 81,785,402 entries) used by the **two memory** checkpoints | 1.18 GB | `6ef63a411e96646766fb1bf813053ad698438aa7787ded99f9d7fefa183fd45d` |
| `gf256_hard_model_v7.pt` | the GF(256) Connect Four V7 hard checkpoint — a *different* research line, published here so the artifact is not only on GitHub | 118 MB | `e196957c349be328b50edd975e6bba9a7a47115c49139279ebb85ab882d2d827` |

**`p_e8_tab_hard.pt` is required** by the two *memory* checkpoints
(`enwik8_e8b_cache_best.pt`, `enwik8_e8l_cache_best.pt`). They store the table
path in their `hard_path` field (`p_e8_tab_hard.pt`) and resolve it relative to
the checkpoint's own directory, so download the table **into the same folder**
as the checkpoint. Without the table, those two cannot be loaded. The
no-memory baseline `enwik8_e8b_alone_best.pt` carries no table and stands alone.

## Measured results (enwik8, standard 5 MB test split)

Bits per byte, lower is better. 1.20 BPC means the text can be stored in 15%
of its size.

### Static evaluation

`params` counts the transformer's parameters only. The hard table adds
81.8 M integer entries on top — as the paper notes, the table size has to be
reported next to the parameter count.

| model | params | context | steps | val | test | probe | table |
|---|---|---|---|---|---|---|---|
| e8b_cache | 86.3 M | 1024 | 250k | 1.0463 | 1.0270 | 56.9% | yes |
| e8l_cache | 39.5 M | 512 | 400k | 1.0350 | 1.0176 | — | yes |
| e8b_alone | 85.3 M | 1024 | 250k | 1.0917 | 1.0750 | 69.2% | no |
| e8f_alone | 38.8 M | 512 | 200k | 1.1193 | 1.1050 | 63.1% | no |

`e8b_alone` and `e8f_alone` are the same architecture **without** the table
inputs, so the table's contribution is the gap between the `*_cache` and
`*_alone` rows.

### Dynamic evaluation ("learning while reading")

After scoring each window the model takes one small training step on it, so
it only ever learns from text it has already been scored.

| model | test | test, learning while reading | gain | step size |
|---|---|---|---|---|
| e8b_cache | 1.0270 | **0.9756** | 0.0513 | rms 5e-06 |
| e8b_alone | 1.0750 | 0.9990 | 0.0760 | rms 1e-05 |
| e8f_alone | 1.1050 | 1.0481 | 0.0569 | rms 5e-06 |
| e8l_cache | 1.0176 | 0.9804 | 0.0371 | rms 5e-06 |
| e8l_cache | 1.0176 | 0.9795 | 0.0380 | rms 1e-05 |

The two `e8l_cache` rows are the **same checkpoint** evaluated at two learning
rates (5e-06 and 1e-05); the lower step size wins.

Published reference: Transformer-XL 277 M with dynamic evaluation reaches 0.94
on the same test file (Dai et al. 2019).

### The gold / silver / platinum line

The round-10 line grew out of the e8 checkpoints above. Three runs of the same
8-layer / d=512 architecture, differing in the table, the context length and
the extra channels:

| run | params | ctx | steps | table | val |
|---|---|---|---|---|---|
| gold | 27.2 M | 512 | 800k | w6lm1 | **1.0347** |
| silver | 27.2 M | 512 | 400k | word6 | 1.0489 |
| platinum | 52.6 M | 1024 | 800k | w6lm1 + related library | 1.0158 |

Platinum is the one with the **related-articles library** (`--related 2
--related_bytes 2048 --rcache_min 6 --age 4,8`), the wide MLP (2.5) and the
intent annealing. The r17 ablation below is what established that recipe.

### r17 — the ablation behind the platinum recipe

60k steps per arm, seed 0 and seed 1, `w6lm1` table throughout. Lower val BPC
is better. `first_letters` is a multiple-choice knowledge probe on the trained
checkpoint.

| arm | what changed | val (s0) | val (s1) | probe (s0) | minutes |
|---|---|---|---|---|---|
| `base` | nothing (27.2 M) | 1.0762 | 1.0752 | 3.031 | 81 |
| `wide16` | `--wide_mlp 1.6` | 1.0646 | 1.0627 | 3.015 | 90 |
| `wide25` | `--wide_mlp 2.5` (52.4 M) | 1.0552 | 1.0543 | 2.999 | 108 |
| `d640` | `--d 640 --heads 10` | 1.0657 | 1.0631 | 3.015 | 102 |
| `anneal` | `--intent 0.1 --intent_anneal 0.2,0.4` | 1.0683 | 1.0674 | 3.021 | 84 |
| `ctx1024` | `--ctx 1024 --batch 16` | 1.0650 | 1.0629 | 3.007 | 90 |
| `hist16k` | `--doc_hist 16384` | 1.0750 | — | 3.032 | 84 |
| `plat` | wide 1.6 + anneal + related + age (37.7 M) | 1.0534 | 1.0549 | 2.994 | 112 |
| `plat_noR` | wide 1.6 + anneal, **no** related (33.2 M) | 1.0565 | 1.0557 | 3.004 | 95 |

Two things to read off this table. **Capacity is the biggest single lever**
(1.0762 → 1.0552 for wide25). And **the related-articles library is worth
about 0.002 BPC on top of the wide+anneal recipe** (plat_noR → plat) — small,
but consistent across both seeds, and it is what the platinum run scales up.

### The two-hop result

The two-hop world is the clean test of the memory: a fact is only answerable by
resolving person → city → country, and the fact exists only in the memory.
Scored on `twohop/test.json`, at the last character of the answer:

| model | h1 (1 hop) | h2 (2 hops) | h2b (bridge) |
|---|---|---|---|
| `th2_alone` (no library) | 1.614 BPC / 0.0% | 0.842 BPC / 1.7% *(chance)* | 0.824 BPC / 2.7% |
| `th2_base` (no library) | 0.280 BPC / 66.7% | 0.842 BPC / 1.3% *(chance)* | 0.604 BPC / 23.8% |
| `th2_related` (library) | 0.116 BPC / 92.5% | 0.146 BPC / 84.5% | 0.126 BPC / 85.2% |
| `th2_related4` (4 articles) | 0.108 BPC / 91.3% | **0.075 BPC / 89.8%** | **0.040 BPC / 92.7%** |

`right` = every byte of the answer was the model's first choice; `1st` = only the
first letter was. Chance for a country is 1.7%.

The library is what unlocks the second hop: without it both models sit at chance
on the 2-hop question (1.3–1.7%) no matter how well they do on one hop, while
the two library models answer 84.5% and 89.8% correctly. Four related articles
per entity push the bridge question from 0.126 to 0.040 BPC.

These numbers are deterministic and reproduce exactly from the published
checkpoints and the published corpora.

### What the memory is worth

The ablation in the paper (`paper/analysis_e8l/analysis.json`) isolates each
component. It was run on the `e8l_cache` checkpoint in a separate harness, so
its baseline ("memory as trained", 1.0630) sits above that run's training-time
validation (1.0350) — the two are measured on different window sets. Read the
rows as deltas against their own baseline, not against the table above.

| configuration | val BPC |
|---|---|
| memory as trained | **1.0630** |
| no long contexts (8+ bytes) | 1.1051 |
| no word expert | 1.0763 |
| no document cache | 1.1612 |
| byte contexts only up to 2 bytes | 1.1665 |
| evidence counts all set to 0 | 1.1135 |
| all tables empty (unigram only) | 1.2928 |
| no memory at all (uniform, no counts) | 6.5112 |
| memory of a *different* window | 12.8174 |

The last row is the control that matters: feeding the model memory from a
different window is catastrophic, so the mechanism genuinely reads the
current document rather than acting as a generic prior.

## Reproducing

```bash
# data
python download_hf_corpus.py            # enwik8 + web-text into data/

# train (the CFG block at the top of run_all.py holds every setting)
python run_all.py --stages gold
python run_all.py --stages e8final

# static evaluation -> paper/results.md
python run_all.py --report

# dynamic evaluation -> runs/p_dyn__*.json
python run_all.py --stages dyn

# the round-10..17 line: one file per round, each holding the exact command
cat r17.txt
cat gold.txt
```

The synthetic corpora are byte-for-byte reproducible from the generators in
the repo:

```bash
python twohop.py make --out data/twohop --seed 0     # verified identical
python thinkworld.py make --out data/think
python thinkworld.py make --out data/think2
python knowledge_test.py
```

The enwik8 / smollm corpora and the trained checkpoints are not in git — they
are reproducible from the commands above. The full parameter surface and the
download commands are documented in `RESEARCH_STATUS.md` in the GitHub repo.

### Loading a published checkpoint

```python
import argparse, torch
from hard_residual_lm import HardModel, build_model   # from the GitHub repo

# weights_only=False is required here: the checkpoint also stores the argparse
# namespace of the training run, which torch cannot load under weights_only=True.
ck = torch.load("enwik8_e8b_cache_best.pt", map_location="cpu", weights_only=False)
args = argparse.Namespace(**ck["args"]); args.device = "cpu"

hm = HardModel.load("p_e8_tab_hard.pt", "cpu").set_runtime(args)
model = build_model(args, hm)
model.load_state_dict(ck["model"])
model.eval()
```

For the round-10..17 checkpoints the same applies, but the table goes with the
w6lm1 configuration:

```python
ck = torch.load("enwik8_gold_best.pt", map_location="cpu", weights_only=False)
args = argparse.Namespace(**ck["args"]); args.device = "cpu"
ck["hard_path"] = "enwik8_gold_table_ab_w6lm1_hard.pt"   # or ab_w6lm1_hard.pt
hm = HardModel.load(ck["hard_path"], "cpu").set_runtime(args)
model = build_model(args, hm)
model.load_state_dict(ck["model"])
model.eval()
```

## Caveats

- The probe is a **multiple-choice knowledge probe**: 65 fixed questions, each
  with 4 candidate answers, scored by which answer costs the fewest bits. The
  first answer is the correct one. It is a diagnostic, not a win rate — and it
  is *not* a game-playing benchmark.
- `e8l_cache` has no `alone` counterpart checkpoint, so its memory
  contribution is inferred from the ablation rather than measured directly on
  that checkpoint.
- The cross-domain transfer claim (code / wiki_de / wiki_en) was never
  measured. The domain stage is prepared but has not been run.
- `--report` does **not** re-run dynamic evaluation, and the component ablation
  is a separate artifact (`paper/analysis_e8l/analysis.json`), not part of
  `--report`.
- The dynamic-evaluation rows depend on the learning rate used during
  evaluation; the numbers above are not reproducible from the checkpoint alone
  without the step size.
- **Platinum is still training.** The published platinum checkpoint is the
  best-so-far at ~455k of 800k steps (val 1.0158). It will be replaced when the
  run finishes. The `r17/` checkpoints are the completed 60k-step ablation.
- The r17 ablation arms ran for 60k steps, not 800k, so their absolute BPC is
  not comparable to the gold/silver/platinum row. Read them against `base` in
  the same table.
- `twohop/th2_related_s0_best.pt` and `twohop/th2_related4_s0_best.pt` were
  published with the same sha256 — the two arms converged to the same weights
  in this seed. The h2/h2b numbers above are from `th2_related4`.

## Citation

TBD — the paper is in preparation.

## Further reading

- Discussion #1 — the release write-up (ablation, mechanism, file list).
- Discussion #2 — "0.9756 BPC on enwik8 — trained in 10 hours on one GPU",
  including the wrong-window control that shows the model reads the document
  rather than acting as a generic prior.
