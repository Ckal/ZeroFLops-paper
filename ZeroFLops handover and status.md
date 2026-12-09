# ZeroFLops: handover and status

Dec 2, 2026 · @Christof

## Summary

Our best measured model scores **1.018 bits per byte on the enwik8 test set, and 0.980 when it keeps learning while it reads** (39.5M parameters, 400k steps). Since then, eleven rounds of controlled short tests have improved the recipe from 1.201 to about 1.148 on validation. That gain is as large as doubling the training.

- **Below 1.0 is likely** (about 70%) with the next long run, the "gold run". The realistic end point is **0.92–0.95 with learning while reading**. That would match Transformer-XL 277M (0.94) with a model about 7× smaller and only the training text.
- **The biggest single finding:** a gate that lets the model decide, at every byte, how much to trust each memory. It costs 7,000 parameters and gave −0.020.
- **The memory itself is saturated:** a bigger cache, longer history and longer contexts gave nothing. The gains now come from how the model *uses* the memory.

Next three steps:

1. Finish round 11 (running) and the long-run-conditions test dl2.
2. Three cheap checks (minutes each): switch gates off one at a time, the corrected J-lens, and learning-while-reading on only part of the model.
3. The gold run (about a day), then tuning of learning-while-reading on validation, the test score, and a "generation 2" run that learns from the gold model.

## Update, 2 December

**Gold finished at 0.9920 on the enwik8 test set, and 0.9607 with learning while reading** (rms, lr 5e-6). Validation barely moved after step 650k (1.0355 to 1.0347) while training reached 0.977: the 27M transformer is full, so more steps will not pay.

**Workspace study, after Anthropic's J-space paper.** Written up as its own side paper: Doc. In short:

- The workspace is small: 4% (gold) to 7% (silver) of the middle-layer variance.
- Removing it costs first letters +0.075 bits per byte, copyable bytes +0.025; random directions that remove the same amount cost about 0.00.
- The memory creates that split: in memory-free models (e8b, e8f) removal costs both kinds equally.
- Between steps 400k and 800k the memory's share of the workspace doubled (6% to 16%) while the workspace shrank (10.8% to 4.0%).
- Correction: copyable bytes resist the swap test in all models, so that is the model's confidence, not the memory.

**Two-hop test** (`twohop.py`, facts only in the memory). One hop: 0% without memory, 68% with tables, 90% with related articles. Two hops: 12% at best, because the lookup found the right city page only 12% of the time. Fixed by giving every library word its own column: now 96% with 4 articles. The rerun (prefix th2) is pending.

**Round 14 is running**, 15 lines: doubt senses, liar training, later senses, staged experts, related articles (2 or 4), age of knowledge, related articles switched on late, the markup stack's contents and the intention head. Base seed 0 reached 1.1255; base saves a snapshot every 2,000 steps for the workspace's birth.

| New since 1 December | What it does |
| --- | --- |
| `workspace.py` | J-lens, J-space, ablation with a matched-norm control, swap, commitment, who writes the workspace, participation ratio, CKA; several checkpoints side by side |
| `experts.py` | Per byte kind: model vs best expert vs oracle, and how often any expert has the right byte in its top 3: knowledge problem or choosing problem? |
| `twohop.py` | Builds the made-up world, the A/B list and scores h1, h2, h2b |
| `--related K`, `--related_bytes`, `--lib_path` | Related-articles memory (expert rcache) from a library of the table text |
| `--age 4,8` | Sense: in how many articles a context occurs, where it was first and last seen |
| `--stack 1` | Sense: which of {{ \[\[ {\| is open innermost, second, third |
| `--intent W`, `--intent_layer` | Training-only head on a middle layer that names the class of the coming word |
| `--foreign_tables 1` | Tables counted from other text than the training text: no leave-one-out |
| `--senses 2`, `--mem_lie`, `--delay` | Doubt features, liar training, experts switched on later |

**Next, in order:** 1. rerun two-hop (th2); 2. `python experts.py --feat runs\gold_best.pt`; 3. after r14, workspace.py on the r14 base snapshots and on the stack and intent models; 4. the Hugging Face post from the side paper.

## Update, 1 December: corrected deletion, private memory, round 12

**The deletion share was too high.** When a training slice was scored with tables that contain it, each byte also found its own count. With that removed (`--loo_eval`, row 2b), about **half** of the long-trained model's knowledge of a slice is deletable, not 79%.

| Model | Weights trained on | Advantage on slice S | Held by the table | In the weights |
| --- | --- | --- | --- | --- |
| silver (400k steps) | all 90 MB | 0.129 | 0.068 (53%) | 0.061 (47%) |
| r13 base (20k steps) | all 90 MB | 0.069 | 0.056 (82%) | 0.013 (18%) |
| r13 half (20k steps) | first 45 MB only; S never seen | none | 0.052 | 0 |

- The longer a model trains, the more it memorizes in its weights.
- Slice S (70–75 MB) is about 0.026 harder than the test text: the half model, which never saw it, scores 1.128 there against 1.102 on the test. Counting that in, the weights' share is somewhat higher than the table shows.
- **Private memory (r13):** if the weights see only half of the text, the short test costs +0.0135; a quarter +0.049; a tenth +0.124 (strong overfitting). Text kept out of the weights is fully deletable.

**Bigger memory plus learning while reading:** silver with 390 MB of memory (enwik8 + 300 MB of enwik9) scores **0.9423** on the test, as low as Transformer-XL 277M with dynamic evaluation (0.94). This uses text outside enwik8. The leak check found 0.26% of 256-byte test snippets verbatim in the extra text (2.53% of 64-byte ones): Wikipedia boilerplate. That is small but should be stated.

**Round 12:** keeping long contexts seen only once (`--long_min 1`) won (−0.0067, both seeds). Word identity for the 20,000 most frequent words (`--exact_words 20000`) and recency-weighted caches did nothing.

## Knowledge test, 30 November: the memory can be swapped

The silver transformer stayed frozen; only its counted memory was rebuilt from different text. **A completely different memory costs almost nothing (+0.002), and more memory helps without any retraining (−0.017, as much as doubling the training).** Deleting an article's counts removes about half of what the long-trained model knew about it (corrected 1 December, see below).

| # | Text scored | Memory built from | Bits per byte |
| --- | --- | --- | --- |
| 1 | test (new text) | training text, as trained | 1.0076 |
| 2 | 5 MB slice S of the training text | training text, S included | 0.7358 |
| 3 | slice S | training text without S | 0.9496 |
| 4 | test | first 5 MB of the training text | 1.1209 |
| 5 | test | first 30 MB | 1.0440 |
| 6 | test | training text + 90 MB more Wikipedia (enwik9) | **0.9906** |
| 7 | test | 90 MB of other Wikipedia only, no enwik8 | 1.0101 |

- **Swap (7):** the transformer has learned a general way to use a memory, not one specific table. Caveat: the other memory is the same kind of text (Wikipedia, same markup); a different kind of text is the harder test.
- **Add (6):** without any training, 0.9906 — the first static result under 1.0. It uses text outside enwik8, so it is a separate experiment, not an enwik8 benchmark result.
- **Size (4, 5, 1, 6):** each doubling of the memory gives about −0.02 to −0.03, shrinking slowly (5 → 30 → 90 → 180 MB).
- **Delete (2, 3):** removing S's counts takes away 0.214 of S's 0.272 advantage over new text (79%). The remaining 0.058 is close to silver's train–validation gap (0.065), which suggests it is what the weights memorized. Caveat: two 5 MB pieces differ in difficulty by a few hundredths; a second slice will confirm it.

## Silver result, 30 November

Silver (8 layers, 27.2M parameters, 400k steps, the new recipe) scores **1.0076 on the test set and 0.9740 with learning while reading**. That beats e8l (39.5M, 1.0176 and 0.9795) with 31% fewer parameters.

| Run | Parameters | Test BPC | + learning while reading | Loss (nats), with learning | Perplexity, with learning |
| --- | --- | --- | --- | --- | --- |
| e8l (old recipe) | 39.5M | 1.0176 | 0.9795 | 0.679 | 1.972 |
| **silver (new recipe)** | **27.2M** | **1.0076** | **0.9740** | 0.675 | 1.964 |

Learning while reading was tuned on validation: rms with lr 5e-6 was best (1e-5 slightly worse, 2e-5 clearly worse).

The curve shows the model is nearly full at 400k steps. Validation improved by only 0.0015 over the last 50k steps, while training error kept falling (gap 0.065). More steps alone won't help much; gold should run about 800k steps with silver as its parent.

## Update, 29 November: the recipe is settled

Round 11 and dl2 are done. The decision: a **silver run** first (400k steps, the first test number with the new recipe), then the **gold run**, which learns from silver as its parent.

| Idea | Short tests (90 MB) | Long-run conditions (5 MB) | In the gold recipe |
| --- | --- | --- | --- |
| Output mixer `--out_mix 1` | −0.009 | not tested | yes |
| Gate also before block 6 `--inject 6,7,8` | −0.004 | not tested | yes |
| Per-byte gate `--gate_pos 1` | −0.020 | **−0.035** | yes |
| Senses + per-byte gate | −0.025 | **−0.044** | yes |
| Parents on top of averaged weights | −0.007 | −0.039 | yes, silver is the parent of gold |
| Weight-decay fix `--wd_skip_1d 1` | not tested | −0.005 | yes |
| Slower average `--ema 0.9999` | not tested | ±0 | no, keep 0.999 |
| Gate also before block 4 | +0.013 (worse) | not tested | no |
| Predict ahead with weight 0.6 | +0.003 (worse) | not tested | no, keep 0.3 |
| 12 layers | −0.016 (but 30k steps: −0.027) | +0.009 (worse) | no, 8 layers |

The round-11 base (all round-10 winners together) reached 1.1429; with the output mixer **1.1338**. That is −0.068 against the first base of 1.2014.

**J-lens with the model's own heads:** what the model knows about the byte after next grows from 0.4 bits (layer 0) to 2.4 (layer 6), stays flat during the loop passes, and reaches 3.5 at the end. For four bytes ahead: 0.9 by layer 6, 2.3 at the end. Predicting ahead creates real planning, and the extra loop passes add nothing to it.

## The idea, in plain words

ZeroFLops gives a small byte-level transformer a **counted memory** as extra input. The counting needs no training and almost no compute ("zero FLOPs"). The transformer learns how to use what the memory offers.

| Memory | What it knows | Built from |
| --- | --- | --- |
| n-gram tables | which byte follows the last 1–6 bytes, and the last 8, 12 or 16 bytes | the training text, counted once (a few minutes) |
| word tables | which letter comes next, given the word so far and the kind of the previous words | word classes with meaning sub-classes, from the training text |
| document cache | repeats inside the current article (contexts of 2–24 bytes, last 8 KB) | the text read so far, at reading time |
| class cache | like the document cache, but for kinds of words | the text read so far |
| senses | where we are in the page (link, template, table, line type) and a scoreboard: how well each memory did on the last 4, 16 and 64 bytes | the text read so far |

**The rules we keep:**

- Only enwik8: 90 MB for training, 5 MB for validation, 5 MB for the test. No outside data, no pretrained models.
- Tables come from the training text only. On training positions they leave out the byte being predicted, so the model cannot cheat.
- Every test byte is scored, with the model reading in overlapping windows.
- Learning while reading ("dynamic evaluation") learns only from bytes already scored. Its settings are chosen on validation; the test is scored once.
- Honest cost: the tables are large (about 1 GB). The claim is about training compute, not storage. The paper should report parameters, table size in bytes, build time and training hours side by side.

## Long runs: the test-set numbers

The best long run so far is **e8l: 1.0176 on the test set, 0.9795 with learning while reading**. None of these runs had the new recipe from the A/B rounds yet.

| Run | Memory | Parameters | Steps | Test BPC | + learning while reading |
| --- | --- | --- | --- | --- | --- |
| e8l | yes | 39.5M | 400k | **1.0176** | **0.9795** (rms, lr 1e-5) |
| e8b | yes, window 1024 | 86.3M | 250k | 1.0270 | 0.9756 (rms, lr 5e-6) |
| e8f | yes | 39.5M | 200k | 1.0334 | not measured |
| e8b\_alone | no | 86.3M | 250k | 1.0750 | 0.9990 |

What these runs taught us:

- **Steps still help at 400k:** 200k → 400k gave −0.016 (same model).
- **A bigger transformer barely helps when the memory is there:** 2.2× the parameters and 2× the window gave about −0.001 once the step difference is taken out. Without memory the same jump gave −0.030.
- **The memory is worth 0.072 at 39M and 0.048 at 86M.**

Published results on enwik8, test set (models trained only on enwik8):

| Model | Parameters | Test BPC |
| --- | --- | --- |
| Transformer-XL | 41M | 1.06 |
| Transformer-XL | 88M | 1.03 |
| Transformer-XL | 277M | 0.99, **0.94 with dynamic evaluation** |
| Adaptive Span | 39M | 1.02 |
| Sparse-MetaTXL | 41M | 1.00 |
| Expire-Span | 38M | 0.99 |
| Transformer-LS | 44M | 0.99 |
| Feedback Transformer | 77M | 0.96 |

Our 1.0176 at 39.5M beats Transformer-XL at 41M and 88M. Expire-Span, Transformer-LS and Feedback Transformer are still ahead without dynamic evaluation.

## The A/B rounds: what won and what did not

Ten free or cheap ideas won, and together they took validation from 1.2014 to about 1.148. Every test: 20,000 steps, 8 layers, 27M parameters, validation set. An idea counts as a win only if two seeds both beat the base by more than twice the seed noise (0.001–0.003).

**Winners that cost (almost) no extra compute:**

| Idea | Option | Gain | Round |
| --- | --- | --- | --- |
| Per-byte gate: whom to trust at this byte | `--gate_pos 1` | **−0.020** | 10 |
| Predict 2–4 bytes ahead (training only) | `--mtp 4` | −0.011 | 4 |
| Memory added again late, through a gate (layer 7 + output) | `--inject 7,8 --inject_mode gate` | −0.010 | 2–3 |
| Short windows first (first 10% of training) | `--ctx_warmup 64,128,256 --ctx_warmup_frac 0.1` | −0.006 | 1 |
| Averaged weights | `--ema 0.999` | −0.005 | 8 |
| Senses, version 2 (scaled correctly) | `--senses 1` | −0.005 | 10 |
| Class cache | `--class_cache 1` | −0.004 | 10 |
| Byte contexts of 6 | tables with `--order 6` | −0.003 | 10 |
| Meaning classes | tables with `--sub_source wide` | −0.002 | 6 |

The gains add up: the first three together gave −0.023; with averaged weights and meaning classes 1.1728; with the per-byte gate and senses **1.1479** (both seeds within 0.001).

**Spending more compute (all about 1.5× the time), round 10:**

| How the extra time is spent | Result |
| --- | --- |
| 30k steps instead of 20k | **1.1455** |
| 12 layers instead of 8 | 1.1565 |
| Layers 2–5 run twice (loop) | 1.1570 |
| Learning from two finished models ("parents"), about 1.7× | −0.007 on top of best (round 9) |

In short training, more steps beat more layers and the loop.

**Long-run conditions (dl.txt):** only 5 MB of text, read about 65 times, dropout 0.3. Here twice the steps gave only −0.001, so more steps no longer help, as in a very long run.

| Run | Validation | vs best |
| --- | --- | --- |
| base | 1.6264 |  |
| best (short start + late gate + predict ahead) | 1.5589 |  |
| best + averaged weights | 1.5149 | **−0.044** |
| best + loop | 1.5736 | **+0.015 (worse)** |
| best + parents | 1.4907 | **−0.068** |

When text has been read many times, averaging and parents help most and the loop hurts. These effects are exaggerated, because 5 MB for 27M parameters is far more extreme than the real long run.

**No effect:**

- **More memory:** cache contexts up to 48 bytes, 16 kept matches, 16 KB history, table contexts up to 32 bytes.
- **The first version of the senses:** about 10× too quiet, fixed in version 2.
- **Word types from a grammar tagger:** NLTK, also an outside tool.
- **Fading the memory dropout.**
- **Adding the memory again at layers 2, 4, 6 with new projections:** this hurt, +0.028.

**Still running:**

- **Round 11:** the output mixer, the gate at more points, more weight on predicting ahead.
- **dl2:** the round-10 winners, a slower average, parents with averaging, 12 layers and the weight-decay fix, all under long-run conditions.

## Inside the model: what it does

The memory makes copying nearly perfect. The transformer works out the situation and decides which memory to trust, byte by byte. What is left is mostly new words, which only knowledge or reasoning can predict.

**Where the bits go (errors.py, best against base):**

- **About 62% of the recipe's gain came from words new to the article.** Only 38% came from words seen before.
- **Copying is already saturated:** names seen before gained only 0.01 bits per word.
- **The largest remaining costs:**
  - new names: 14% of all bits
  - new medium-frequency words: 15%
  - small words like "the", "in", "and": 17%; "the" alone costs 2.1 bits each time

**Whom the model trusts (gates.py, per-byte gate model):**

- **Long contexts (8–16 bytes) are trusted most:** gate about 1.9. They sit at the top inside known phrases and drop to almost zero where something new starts.
- **The cache is trusted only when it is sure:** gate 1.00 when it gives over 90% to one byte, 0.49 otherwise. It is also high for markup (0.90).
- **The word tables are trusted inside words** (1.19), less at first letters (0.91).
- **The 2-byte context helps right after a space** (0.35), against about 0.02 inside words.
- **Some gates are negative.** The model takes back early hints (short contexts, count statistics) once it has its own picture.
- **The fixed senses are really used:** the structure facts carry about 6.6% and the scoreboard 7.9% of what is added before layer 8.

**How a copy happens (causal.py, "…the Seine. …the river in Paris is the S"):**

- The answer "eine" is copied from the earlier "Seine". Layers 4–5 at its letter "i" carry 44% on their own. Layers 6–8 at the last position pick it up, and the memory adds 11%.
- In the 12-layer long-run model one single state carried 95%. The short-trained model spreads the same circuit wider.

**Thinking ahead (jlens.py, loop model trained to predict ahead):**

- The middle layers hold 1.2–2.5 bits about the byte *after* the next one; the base model held 0.19. So training to predict ahead makes the model plan ahead.
- The earlier "0.000" in the last row was a limit of the measuring method, not of the model. The tool now reads that state with the model's own predict-ahead heads.

**Earlier probes (probe\_layers.py):** the layers knew little about "inside a template" or "kind of line". That led to the senses.

**Checks run on 27 November:**

- **Switching gates off one at a time** (63 windows, so small numbers are noisy):
  - The long-context gate matters most: +0.021 at the output, +0.009 before layer 8.
  - Then the cache: +0.011 and +0.008.
  - The constant count-statistics gate at the output: +0.006.
  - The negative short-context gates barely matter (at most +0.003): mostly decoration.
  - The senses work before layer 8 (+0.002, +0.003), not at the output.
- **J-lens, final state read by the predict-ahead head:** 2.3 bits about the byte after next, almost as much as the middle layers (2.5).
- **Learning while reading on part of the model** (500 KB of validation, 1.1670 without):

| What adapts | Weights | Result | Gain |
| --- | --- | --- | --- |
| All weights | 27.1M | 1.1580 | −0.009 |
| Interface (gates, memory projection, norms, output head) | 839k | 1.1634 | −0.004 |
| Only the gates, lr 1e-4 | 9,252 | 1.1644 | −0.003 |
| Only the gates, lr 1e-5 | 9,252 | 1.1663 | −0.001 |

About 30% of the gain needs only the gates (0.03% of the weights). Most of it needs all weights: while reading, the model adapts what it knows, not only whom it trusts.

## How far can we go

**Below 1.0 is likely (about 70%) after the gold run, and about 0.95 with learning while reading (about 60%).** With generation 2 and the Transformer-XL memory, 0.92–0.94 is possible. Under 0.90 is unlikely (about 10%).

&#91;embedded content: e8l measured on the enwik8 test set; the rest are estimates from this project's measurements (step doubling −0.016 at 400k, recipe gains discounted by half); reference from the Transformer-XL paper\]

The same scores in other units. Loss = BPC × 0.693; perplexity = 2^BPC; the test file holds 5,000,000 bytes.

| Bits per byte | Loss (nats per byte) | Perplexity per byte | Test file compressed to |
| --- | --- | --- | --- |
| 1.0176 | 0.705 | 2.025 | 621 KiB |
| 1.00 | 0.693 | 2.000 | 610 KiB |
| 0.98 | 0.679 | 1.972 | 598 KiB |
| 0.96 | 0.665 | 1.945 | 586 KiB |
| 0.94 | 0.652 | 1.919 | 574 KiB |
| 0.92 | 0.638 | 1.892 | 562 KiB |

**Why not much lower:** about half of the remaining bits are names and facts an article mentions for the first time. Only outside knowledge could predict those, and our rules exclude it. The whole remaining race is fought over about 50 KiB of the 5 MB test file.

## Open questions and decisions

The one real open decision is depth: 8 layers with 1.2M steps, or 12 layers with 800k. Both take about a day. Everything else is decided by measurements.

| Question | Evidence so far | Call |
| --- | --- | --- |
| 8 layers × 1.2M steps, or 12 × 800k? | Short tests: more steps won (1.1455 against 1.1565). Long runs: a bigger transformer bought almost nothing. dl2 tests depth on 5 MB, which is 18× more data-starved than the real run (0.19 against 3.3 bytes per parameter), so it can't decide alone. The difference is probably 0.005–0.01. | Open. Either a "depth duel" at full data first (one night), or 8 layers × 1.2M |
| Loop in the gold run? | Same compute: steps win. Long-run conditions: the loop got worse (+0.015). | **No** |
| Weight-decay fix (`--wd_skip_1d 1`) | Standard practice in every modern recipe; matters more in long training | **Yes**, even if dl2 shows nothing |
| Averaged weights: 0.999 or 0.9999? | 0.999 measured on enwik8 (−0.005). dl2's 0.9999 averages over half of a 20k run, which is unfair to it. | **0.999** |
| Parents (born-again)? | Big gains under long-run conditions (−0.068), but they need a parent trained the same way | **Generation 2** after the gold run |
| Learning while reading: everything or only the gates? | Not measured yet | Run the `--dyn_scope` ladder |
| Memory of the model's own past states (Transformer-XL style) | Not built; the biggest untested lever with published evidence | After the gold run |

**External feedback: where we agree and where we don't.**

- **Agreed and fixed:**
  - The senses were too quiet.
  - The J-lens last row was a limit of the method.
  - Weight decay also shrank norm gains and gate numbers.
  - The gates needed a causal test (`--ablate`).
- **Agreed, but later:**
  - Finer word identities (`--exact_words 20000`) and a cache that trusts recent matches more (`--cache_decay 2048`): round 12.
  - A knowledge probe, a two-seed ensemble and a table-size curve: for the paper.
- **Disagreed:**
  - "The transformer only routes." 62% of the recipe's gain came from new words, and the gate works only because the transformer first works out the situation. The reviewer accepted this.
  - Tuning learning rate and dropout at 20k steps: those results don't carry over to a run 60× longer.

**Christof's view:** the transformer has more to reason about, so depth may matter more than the short tests show. The depth duel is the fair way to test this at full data.

## The plan, with commands

The order: finish the tests (about a day), run the gold run (about a day), score it, then generation 2. All commands run in the project folder with `.venv-c4`.

1. **Round 11, running now.** Then the long-run-conditions test: `python ab.py dl2.txt --folder ab_dl2 --prefix dl2`
2. **Cheap checks (minutes each, can run beside the A/B rounds):**
   - Which gates do real work: `python gates.py --feat runs\r10_senses_pos_s0_best.pt --test_file data\enwik8.valid --windows 256 --ablate`
   - How far ahead each layer plans: `python jlens.py --feat runs\ab_best_loop2_s0_best.pt --test_file data\enwik8.valid --text_file data\enwik8.valid --offset 1000000 --length 600`
   - Learning while reading, on part of the model; run it with `--dyn_scope all`, `iface` and `gates`, and for `gates` also with `--dyn_lr 1e-4`: `python hard_residual_lm.py --mode eval --ckpt runs\r10_senses_pos_s0_best.pt --val_file data\enwik8.valid --data data\enwik8.train --dyn_mode rms --dyn_lr 1e-5 --dyn_scope iface --eval_bytes 500000`
3. **Optional depth duel (one night, full 90 MB, same time for both):**
   - 8 layers, 150k steps: the gold command below with `--steps 150000 --dropout 0.2 --tag duel8`
   - 12 layers, 100k steps: the gold command below with `--layers 12 --inject 11,12 --steps 100000 --dropout 0.2 --tag duel12`
4. **The gold run** (8-layer version; add the round-11 winners when they are known). It takes about a day and restarts with `--resume` if it stops: `python hard_residual_lm.py --data data/enwik8.train --val_file data/enwik8.valid --test_file data/enwik8.test --load_hard runs\ab_word6_hard.pt --d 512 --layers 8 --heads 8 --ctx 512 --batch 32 --steps 1200000 --lr 0.0004 --warmup 2000 --dropout 0.3 --rope --arch modern --hard_feature --words --cache --cache_keep 8 --doc_hist 8192 --cache_orders 2,3,4,5,6,8,10,12,16,24 --class_cache 1 --senses 1 --mem_drop 0.05 --ctx_warmup 64,128,256 --ctx_warmup_frac 0.05 --inject 7,8 --inject_mode gate --gate_pos 1 --mtp 4 --ema 0.999 --wd_skip_1d 1 --eval_every 5000 --save_every 1 --patience 0 --slide_eval --sample 0 --tag gold8 --out runs --resume`
   - 12-layer version: `--layers 12 --inject 11,12 --steps 800000 --tag gold12`
   - Learning rate 0.0004 and dropout 0.3 are the settings of the e8l long run, measured at that length.
5. **Score the gold model:** tune learning while reading on validation (rms, lr 3e-6 / 5e-6 / 1e-5 / 2e-5; scopes all / iface / gates), then score the test once with the best setting.
6. **Generation 2:** the same command with `--self_teacher runs\gold8_best.pt --tag gold8_gen2`. The new model learns from the real text and from its parent. It takes about 1.3× the time.
7. **Later:**
   - The memory of the model's own past states (Transformer-XL style).
   - Round 12 (`--exact_words 20000`, `--cache_decay 2048`).
   - For the paper: a two-seed ensemble, a knowledge probe, and a curve of score against table size.

## Tools and files

One trainer, one experiment runner, seven tools that look inside. All are in github.com/Ckal/ZeroFLops-paper.

| File | What it does |
| --- | --- |
| `hard_residual_lm.py` | The trainer: builds the tables (`--mode hard`), trains, evaluates (`--mode eval`), learns while reading (`--dyn_*`), resumes stopped runs |
| `ab.py` | Runs a list of A/B experiments overnight, two seeds, writes `results.md`; `--prefix` keeps run files of different lists apart |
| `run_all.py`, `search.py` | The older pipelines: long runs, the settings search |
| `gates.py` | Whom the model trusts at each byte; `--ablate` switches gates off one at a time |
| `causal.py` | Where an answer is prepared: copies one state from a clean run into a corrupted one |
| `jlens.py` | How far ahead each layer "thinks" (Jacobian lens, plus the predict-ahead heads) |
| `errors.py` | Which kinds of words cost the bits; compares two models |
| `analyze.py` | Layer-by-layer readout, attention distances, layer similarity, how strongly each memory input is used |
| `trace.py` | Byte-by-byte trace of each memory and each layer on a real text |
| `probe_layers.py` | Which facts each layer knows (in a link, line type, next word type) |
| `topic_test.py` | Whether topic words help (they help little) |
| `label_teacher.py` | Labels from an outside model; not used for enwik8 by our rules |
| `leak_check.py` | Checks that no test text leaks into the tables |

Experiment lists:

| File | Content | Status |
| --- | --- | --- |
| `experiments.txt` | Rounds 1–9, base 1.2014 | done |
| `r10.txt` | Memory, senses v2, per-byte gate, architecture | done |
| `dl.txt` | Long-run conditions, part 1 | done |
| `r11.txt` | Output mixer, gate at more points, predict-ahead weight | running |
| `dl2.txt` | Long-run conditions, part 2 (incl. 12 layers, weight-decay fix) | next |
| `late.txt` | Old senses added late | outdated, skip |

New trainer options since the last doc: `--ema`, `--self_teacher`, `--senses`, `--gate_pos`, `--out_mix`, `--wd_skip_1d`, `--dyn_scope`.

## Glossary

| Word | Meaning |
| --- | --- |
| BPC (bits per byte) | How many yes/no questions the model needs, on average, to pin down the next byte. Lower is better. |
| Loss | The same in nats: BPC × 0.693 |
| Perplexity per byte | 2^BPC: how many equally likely choices the model is torn between. 2.0 = a coin flip. |
| Validation / test | Validation text is used to choose settings. The test text is scored once at the end. |
| Seed, wobble | The random start of a run. Two seeds show how much a result moves by chance. |
| Hard model, memory | The counted tables and caches (no training) |
| n-gram | A context of the last n bytes |
| Gate | A learned number that says how much of a memory input is added at a layer |
| Per-byte gate | A gate that changes at every byte, computed from what the model currently knows |
| Senses | Structure facts (where in the page) and the scoreboard (how well each memory did recently) |
| Predict ahead (MTP) | During training the model also guesses the bytes 2–4 ahead; this makes it plan |
| Averaged weights (EMA) | Validation and the saved model use an average of the recent weights instead of the last step |
| Parents (born-again) | A new model learns from the real text and from the predictions of finished models |
| Learning while reading (dynamic evaluation) | During scoring, the model takes a small learning step after each piece it has scored |
| Loop | Running some layers several times with the same weights |
| Short windows first | The first part of training uses shorter texts, so the basics are learned faster |
| J-lens | A way to read how much a layer already "thinks" about later bytes |
| Causal tracing | Copy one inner state from a clean run into a corrupted one and see whether the answer comes back |
| Long-run conditions | Training that has read the same text many times, where more steps stop helping |
| Transformer-XL memory | Keeping the model's own inner states of earlier text, so it can look further back |
