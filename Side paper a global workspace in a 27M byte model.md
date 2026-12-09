# Side paper: a global workspace in a 27M byte model

Dec 2, 2026 · @Christof

## Abstract

A 27M-parameter byte model with a counted memory has a small, causal workspace of the kind Anthropic found in Claude, and the memory decides which work goes through it. We run the J-lens and J-space measurements of Gurnee, Sofroniew et al. (2026) on our enwik8 models, with a matched-norm control and 95% intervals over text windows.

- **Size:** the workspace holds 4% (gold) to 7% (silver) of the variance in the middle layers, with 16 to 25 active J-vectors.
- **Causal role:** removing it in layers 2-7 costs first letters of words +0.075 bits per byte and copyable bytes only +0.025. Random directions that take away the same amount cost about 0.00.
- **The memory creates the split:** in two memory-free models of 39M and 86M parameters, removal hurts copyable bytes and first letters equally (+0.157/+0.158 and +0.056/+0.056).
- **Training moves work into the memory:** over gold's 800k steps the memory's share of the middle-layer workspace rises from 6% to 16%, while the workspace shrinks from 10.8% to 4.0% of the variance.
- **Two hops:** facts that exist only in the memory are used for one hop (92.5% right); two hops failed at first because the retrieval missed the right page, not because of the transformer — fixing the retrieval took the two-hop answer from 12.3% to 89.8%.

Limits: one model family, 24,576 bytes per measurement, byte kinds as a stand-in for tasks, and J-vectors that are bytes rather than words.

## 1 Introduction

Anthropic's July 2026 paper finds a small set of privileged directions in Claude, the J-space, that holds what the model is about to say and is needed for flexible multi-step work but not for fluent text. Its limitations say: "we do not know whether smaller models have an equally rich workspace, a proportionally smaller one, a less reliable one, or none at all" ([paper](https://transformer-circuits.pub/2026/workspace/index.html)).

Our model is a good test bed for that question for three reasons:

- It is small: 27.2M parameters, 8 layers, width 512, trained on enwik8 only.
- Its knowledge is partly outside the weights, in counted tables we can swap, grow, shrink or delete without retraining.
- Its state splits exactly into the byte input, what the memory wrote and what the transformer blocks wrote, so we can ask who fills the workspace.

The main model results are in the ZeroFLops paper draft: gold reaches 0.9920 bits per byte on the enwik8 test set, and 0.9607 when it keeps learning while it reads. This side paper is about what happens inside.

## 2 The model: memory, then thinking, then memory again

&#91;embedded content: gold, 8 layers, width 512 · shares from workspace.py on 24,576 validation bytes\]

The counted memory is read three times: at the input, by learned gates before layers 7 and 8, and by a per-expert mixer at the output. Tables are counted from the enwik8 training text only; no external data or models.

## 3 Method

All measurements come from one script, `workspace.py`, on 96 windows of the enwik8 validation set (24,576 scored bytes). The J-lens is built as in the paper; everything else is ours.

| Measurement | What it is | What it answers |
| --- | --- | --- |
| J-lens | Average Jacobian of the final state (positions t' >= t) with respect to layer l's state (position t); one J-vector per byte = rows of head x norm gain x J | What each layer is about to say |
| J-space share | Sparse non-negative decomposition of the centred state into at most 25 J-vectors; share of the variance it explains | How big the workspace is |
| Ablation | In a band of layers, project out the 10 most active J-vectors that are not among the model's own top-10 answers | Is the workspace needed, and for which bytes? |
| Matched-norm control | 10 random directions, rescaled to remove exactly as much as the J-space ablation did | Is it the J-space or just any damage? |
| Swap | Move the J-space weight of the model's first choice onto its second choice (strength 1 and 2), middle band | Does the answer follow the workspace? |
| Commitment | First layer from which the answer, read through the output path, stays the final answer | When is each byte decided? |
| Who writes | The state = byte input + memory writes + block writes; each writer's share of the J-space part | How much of the workspace does the memory fill? |
| Participation ratio | (sum of eigenvalues)^2 / sum of squares, for the state, memory writes and block writes | How many directions are really used? |
| Linear CKA | Similarity of the states of every pair of layers | Do layers form stages? |

Bytes are sorted into four kinds by one fixed memory: **memory sure** (an expert gives at least 90% to one byte), **first letters of words**, **rest of words**, and **spaces, punctuation, markup**. Error bars are 95% intervals from resampling whole windows, paired between clean and edited runs.

Two departures from the paper: our J-vectors are bytes (256) in a 512-wide state, so they span at most half the space; and because much of our answer arrives from the memory at the output, commitment reads each layer through the model's own output path (memory at the output, head, mixer).

## 4 Results: a small workspace that does the choosing

Both long-run models have a workspace of 4-7% of the middle-layer variance, it is causal, and it is used for choices rather than for copying.

&#91;embedded content: workspace.py, gold\_best.pt, 96 windows of enwik8.valid (24,576 bytes)\]

The random control removes exactly as much as the J-space ablation and costs at most +0.008 per kind; every J-space cost lies outside it. Spaces, punctuation and markup suffer most: decisions such as where a word ends or which bracket closes run through the workspace.

| Measure (validation, 24,576 bytes) | silver (395k steps) | gold (800k steps) |
| --- | --- | --- |
| Bits per byte on these windows | 1.0622 | 1.0467 |
| J-space share of the variance, layer 4 | 7.1% | 4.0% |
| Active J-vectors, layer 4 | 24.6 | 15.8 |
| Memory's share of the workspace: input / layer 1 / layer 4 | 92% / 50% / 13% | 92% / 46% / 16% |
| Directions used (participation ratio), layer 4: state / block writes / memory writes | 226 / 268 / 23 | 210 / 257 / 25 |
| Fixed already at the input: memory-sure bytes / first letters | 83% / 25% | 88% / 30% |
| First letters fixed only in layers 7-8 | 50% | 50% |
| Swap at strength 2 follows: first letters / memory-sure (random direction) | 19.6% / 2.3% (7.3% / 1.0%) | 18.9% / 2.6% (6.6% / 0.8%) |
| Pure J-lens, next byte right at layer 8 | 57.9% | 63.9% |

- **Two humps.** Bytes the memory is sure of are fixed at the input; first letters are decided late, half of them only in layers 7 and 8.
- **Three stages.** Linear CKA groups the layers into input and layer 1, layers 2-6, and layers 7-8, like the early, middle and small late block in the paper.
- **A narrow broadcast.** The memory writes into about 25 directions; the transformer blocks use about 250 in the middle layers.
- **The swap is steering, with a caveat.** Moving the first choice's weight to the second flips 19% of first letters against 7% for a random direction. Copyable bytes barely flip, but section 5 shows that is mostly the model's confidence, not the memory.

## 5 Twins without memory: the split comes from the memory

In models without a memory, removing the workspace hurts copyable bytes exactly as much as first letters; with a memory, copying moves out of the workspace. We compare silver, given a smaller 30 MB memory so its score comes close, with two memory-free models trained on the same text. All three are sorted into byte kinds by the same memory.

| Measure | silver + 30 MB memory | e8b, no memory | e8f, no memory |
| --- | --- | --- | --- |
| Parameters, layers x width | 27.2M, 8 x 512 | 86.3M, 12 x 768 | \~39M, 12 x 512 |
| Bits per byte on these windows | 1.101 | 1.122 | 1.149 |
| Answer readable at the input (output path) | 62% | 16% | 16% |
| Median layer where the answer is fixed: memory-sure / first letters | input / 7 | 9 / 11 | 9 / 11 |
| Workspace removal, layers 2 to L-1: first letters / memory-sure | **+0.098 / +0.050** | +0.056 / +0.056 | +0.157 / +0.158 |
| Same with random directions, first letters | +0.005 | +0.015 | +0.036 |
| Swap at strength 2 follows: first letters / memory-sure | 18.8% / 2.7% | 14.0% / 2.4% | 16.5% / 3.4% |

- **Without memory everything is decided late.** Even bytes that could be copied are fixed only in layers 9-11 of 12.
- **The automatic/flexible split is created by the memory.** Only the memory model spares copyable bytes when the workspace is removed. Anthropic lists "which tasks require the J-space" as open; here the boundary moves when knowledge moves into counts.
- **Correction to section 4:** copyable bytes resist the swap in all three models (2.4-3.4%). That resistance comes from the model's confidence in those bytes, not from the memory.
- **Idle layers.** In the 86M model, layers 6-10 are nearly identical (CKA 0.99-1.00, about 4 directions used): those layers do almost nothing, consistent with our earlier finding that 12 layers did not pay off.

A fourth memory-free model (p\_main\_alone, 1.73 bits per byte) was undertrained and is left out.

## 6 Onset: the workspace forms early and reorganises late

The split between choices and copying is already in place at step 100k; between steps 400k and 800k the workspace shrinks and the memory's share of it doubles.

&#91;embedded content: workspace.py on gold\_step100000-400000 and gold\_best (step 800k), 24,576 validation bytes each\]

- **Early and stable:** from 100k to 800k, workspace removal costs first letters +0.075 to +0.097 and memory-sure bytes +0.024 to +0.032; the swap flips 19-21% of first letters.
- **Late reorganisation:** in the same 400k-800k stretch, active J-vectors drop from 23.3 to 15.8, and reading layer 1 with the pure J-lens jumps from 3.8% to 25.5% next byte right (0.2% at step 100k).
- **Not only the learning rate:** silver ends with a decayed learning rate too, yet keeps 24.6 active J-vectors and 7.1% share. The longer run, not the schedule alone, makes the change.
- **Still open:** the birth of the workspace before step 100k. The r14 base run saves snapshots every 2,000 steps for that.

## 7 Facts only in the memory: the two-hop test

A small model answers questions about people it never read about, using facts that exist only in its memory, for one hop; two hops failed at first because the retrieval missed the right page. `twohop.py` builds a made-up world: 12,000 people live in 600 cities in 60 countries. Every fact is written only into the memory (one page per city, one per person). The transformer (4 layers, width 256, 8,000 steps) trains on dossiers about 80% of the people and is tested on 1,800 it never saw.

| Model | h1: "Zorbin lives in \[Quellar\]" | h2: "... lives in a city in \[Mavoria\]" | h2b: city given in the text | Validation bits per byte |
| --- | --- | --- | --- | --- |
| No memory | 0% | 1.3% | 2.3% | 0.406 |
| Tables | 67.7% | 2.0% | 39.8% | 0.308 |
| Tables + 2 related articles | 90.3% | 3.0% | 28.0% | 0.300 |
| Tables + 4 related articles | 88.8% | 12.3% | 39.8% | 0.301 |

Answer fully right (every byte the model's first choice), 600 questions per kind; chance for a country is 1.7%. Validation is the mean of two seeds, except no memory.

The rerun with the fixed retrieval (`ab_twohop2`, prefix `th2`, every library word
in its own slot) is the one published on Hugging Face
(`Chris4K/zeroflops-enwik8-lm`, `twohop/`). It is the same world, the same
architecture and the same 8,000 steps, with the hashed-word-slot collision
fixed; the first table above is the *pre-fix* run.

| Model (rerun, `th2`) | h1 | h2 | h2b | Validation bits per byte |
| --- | --- | --- | --- | --- |
| No memory (`th2_alone`) | 0.0% | 1.7% | 2.7% | 0.4062 |
| Tables (`th2_base`) | 66.7% | 1.3% | 23.8% | 0.3079 |
| Tables + 2 related articles (`th2_related`) | 92.5% | 84.5% | 85.2% | 0.2950 |
| Tables + 4 related articles (`th2_related4`) | 91.3% | 89.8% | 92.7% | 0.2945 |

Same protocol: answer fully right, 600 questions per kind, chance for a country
is 1.7%; validation is the mean of two seeds, except the no-memory model.

- **One hop works only through the memory:** 0% without it, up to 92.5% with it.
- **The retrieval fix moved the two-hop result from 12.3% to 89.8%.** Before
  the fix the lookup put the right city page among the top 4 articles only 12%
  of the time, and the answers matched that 12% — the two hops were blocked by
  retrieval, not by the transformer. Giving every library word its own slot
  raised the city page to 83% (top 2) and 96% (top 4), and the rerun answers
  the two-hop question 89.8% of the time.
- **A hop in the weights.** The tables-only model gets 23.8% on h2b although
  the facts are only in the memory: cities are shared between training and test
  people, so it learned city to country in its own weights. Hop one comes from
  the memory, hop two mostly from the weights once the retrieval works.

## 8 Limits and corrections

The results hold for one model family on 24,576 bytes per measurement; the absolute workspace size cannot be compared with Claude's.

- **Not comparable in size:** 256 byte J-vectors in a 512-wide state can cover at most half the space; Claude has far more tokens than width.
- **Byte kinds are stand-ins for tasks.** Choosing a first letter is a decision, not multi-step reasoning; the two-hop test is the first real task.
- **Bytes, not concepts.** A city name is many bytes, so a concept-level lens (word classes) is still missing.
- **The pure J-lens misses the memory at the output.** About 23-31% of answers are never fixed in the stream alone; we therefore also read through the output path.
- **One run per model, one seed per snapshot series.** Intervals cover the windows, not the training randomness.
- **Twins differ in more than the memory:** size, depth and training length differ too.

Corrections made during this work:

1. Swap resistance of copyable bytes was first read as a memory effect; the twins show it is confidence.
2. The first random control removed less than the J-space ablation; it now removes exactly the same amount.
3. The first two-hop result was read as a reasoning failure; it was a retrieval failure.

## 9 Next steps

The next measurements decide the next architecture change: is the hop-1 answer already in the workspace before the model needs it?

- [x] Rerun two-hop with the improved retrieval (`ab.py twohop.txt --folder ab_twohop2 --prefix th2`) — done; the rerun is in `ab_twohop2/results.md` and published as `twohop/` on Hugging Face.
- [ ] Probe the workspace on h2 questions: is the city readable in layers 2-6 before the country is written? Yes means only a second lookup is missing; no means the intention head should put it there first.
- [ ] Workspace-addressed memory: let the workspace's content select the next lookup (city to country), fed back through a gate.
- [ ] Birth of the workspace: run workspace.py on the r14 base snapshots (every 2,000 steps).
- [ ] Concept-level lens over word classes instead of bytes.
- [ ] Seeds: repeat silver-size runs with a second seed for intervals over training randomness.
- [ ] r14 models with the stack sense and the intention head: do they change the workspace, especially for markup and first letters?

## Appendix: commands

```
python workspace.py --feat runs\silver_best.pt runs\gold_best.pt --test_file data\enwik8.valid --windows 96
python workspace.py --feat runs\gold_step100000.pt runs\gold_step150000.pt runs\gold_step200000.pt runs\gold_step400000.pt runs\gold_best.pt --windows 96 --out runs\workspace_gold
python workspace.py --feat runs\silver_best.pt runs\p_e8b_alone_best.pt runs\p_e8f_alone_best.pt --load_hard runs\knowledge\k_small30_hard.pt --windows 96 --out runs\workspace_twin
python twohop.py make
python ab.py twohop.txt --folder ab_twohop --prefix th
python twohop.py score --feat runs\th_alone_s0_best.pt runs\th_base_s0_best.pt runs\th_related_s0_best.pt runs\th_related4_s0_best.pt
python experts.py --feat runs\gold_best.pt
```

Raw numbers per layer and model: `runs/workspace*/workspace.json`; pictures per model: `runs/workspace*/<model>.png`.

## Sources

- Gurnee, Sofroniew et al., "Verbalizable Representations Form a Global Workspace in Language Models", Anthropic, July 2026: [transformer-circuits.pub](https://transformer-circuits.pub/2026/workspace/index.html), [arXiv 2607.15495](https://arxiv.org/pdf/2607.15495)
- [Anthropic research post](https://www.anthropic.com/research/global-workspace)
