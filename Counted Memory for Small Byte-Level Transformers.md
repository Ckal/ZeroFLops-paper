# Counted Memory for Small Byte-Level Transformers

Nov 6, 2026 · @Christof

## Summary

A small byte-level transformer learns faster and predicts better when it reads a counted, gradient-free memory of its training text, and that memory can be grown after training without touching the transformer's weights.

The memory ("hard model") is a set of count tables built in one pass: byte contexts of 1–5 bytes, hashed long contexts of 8/12/16 bytes, and word-class contexts. At every byte, each table's prediction and its evidence count are extra inputs to the transformer. Leave-one-out keeps training honest.

| Result | Val BPC (lower is better) | Change |
| --- | --- | --- |
| Transformer alone, 26M parameters (stopped at step 30,500) | 1.555 | — |
| Same transformer + counted memory from 180 MB (step 58,000; at equal steps the gap was 0.12–0.14) | 1.430 | −0.125 |
| Same trained model, memory rebuilt from 1 GB, **no training** | 1.376 | −0.054 |
| + 5,000 fine-tune steps | **1.363** | −0.067 |

Three findings carry the project:

1. **Counted memory helps a small transformer.** At equal steps the gap was 0.12–0.14 BPC, and the memory version reached the alone model's best score in about 2.3× fewer steps (step 13,000 vs 30,500).
2. **The memory can be upgraded without training.** Counting five times more text lowered BPC by 0.054, in all 20 validation blocks, at zero training cost. The same 5,000 extra steps with the old memory gained only 0.007.
3. **The gain is not copied validation text.** At most about 0.01 BPC of it can come from verbatim duplicates.

Two results are modest: distilling a 1.5B teacher added about 0.02–0.03 BPC, and none of this makes the model factual. Scores are measured on 2,048 windows spread over 20 MB of validation text; a separate test set is still missing.

## How we got here

The project started as a float-free language model and ended as a hybrid: counted memory plus a normal small transformer. Each step was driven by a measured limit.

| Stage | What we tried | What we measured | What it taught us |
| --- | --- | --- | --- |
| GF(256) integer LM | XOR and table-lookup trunk, float readout, trained soft then hardened | Hard 3.071 BPC, soft 2.902, vs a tuned trigram at 2.428 (Tiny Shakespeare) | The additive readout cannot express joint contexts that a trigram can |
| Connect Four with the GF(256) policy | Same architecture on game transcripts | Beats random 85.2%, loses to a 1-ply win/block rule (37.2%) | Teacher agreement is not game strength; no lookahead, no 4-cell AND |
| Integer training plan | Exact last-layer optimisation, voting, verification | Planned, not run | Superseded once counting alone beat the trigram |
| Counting model ("hard model") | Byte n-gram counts, orders 0–4/5, Witten-Bell | 2.346 BPC on Tiny Shakespeare with no training | Counting gets the local statistics nearly for free |
| Hard model + transformer | Counts as a residual on the output, then as an input | Input beats residual (1.839 vs 1.852 at 11M) | The transformer must be free to ignore the counts |
| Richer memory | Long contexts 8/12/16 bytes, word classes, teacher tables | 1.880 → 1.713 at 11M, same steps | More kinds of evidence help more than finer smoothing |
| Plug-in memory | Rebuild tables from 1 GB, keep the trained transformer | 1.430 → 1.376 with no training | Knowledge can be added by counting |

The GF(256) code and Connect Four results are in the public repository ([Ckal/connect-four-gf256](https://github.com/Ckal/connect-four-gf256)). Everything after the counting model is in `hard_residual_lm.py`.

## The system at a glance

&#91;embedded content: system overview · hard\_residual\_lm.py\]

The tables are counted once from text, and the transformer reads every expert's prediction at every byte. Because the tables are separate from the weights, they can be rebuilt from more or different text and plugged into the trained model.

## Components

The hard model is a file of count tables; the transformer is an ordinary byte-level GPT that reads them as extra input.

**Experts in the hard file.** Each predicts the next byte on its own, using interpolated Witten-Bell smoothing (a longer context is trusted more when seen often and followed by few different bytes).

| Expert | Context | Storage | Entries (180 MB / 1 GB) |
| --- | --- | --- | --- |
| ngram | Last 1–5 bytes, exact | Sorted (context, next byte) → count | 12.8 M / 35.5 M |
| ngram\_long | Last 8, 12, 16 bytes, 55-bit hash, contexts seen at least twice | Same | 77.7 M / 400.3 M |
| word | Class of previous word + current word so far; classes of two previous words + current word so far | Same | 52.7 M / 167.0 M |
| teacher (optional) | Last 1 and 3 bytes, filled with teacher probabilities instead of counts | Same, fractional counts | 2.2 M (180 MB labels) |

Word classes: the 50,000 most frequent words, clustered into 254 classes by k-means, either from word co-occurrence in the corpus (PPMI + SVD) or from an embedding model (MiniLM was tested). Example classes: *the their his your these its our each her both* and *be have use do see need take know find include*.

**Leave-one-out.** During training every queried position already sits in the tables, so its own count is subtracted first. Without it the word expert looked like 1.17 BPC on training text instead of an honest 2.65 (Tiny Shakespeare test).

**Transformer input.** At every byte the transformer gets, per expert, all 256 log-probabilities (clipped at −16, divided by 16), plus log(1 + evidence count) for every table looked up. One linear layer adds this to the byte embedding (`--hard_feature`). An output residual mode exists but lost to the input mode.

**Distillation (optional).** `label_teacher.py` runs a teacher LLM over the training text and stores its top-8 next-byte probabilities per byte. Token probabilities are turned into byte probabilities by summing, at each byte inside a token, over the teacher's 256 most likely tokens that agree with the bytes so far. The loss becomes (1 − α) · cross-entropy + α · cross-entropy against the teacher's top 8.

**Plug-in memory.** A hard file can be rebuilt from different or more text (same word classes via `--classes_from`) and used with an already trained transformer (`--mode eval`, or `--init` for a short fine-tune). Validation text is located in the new text by 4 KB probes and removed before counting (`--val_data`).

## Setup

All main runs use English web text from a SmolLM corpus subset, one RTX 5090 and the same transformer shape.

| Item | Value |
| --- | --- |
| Main corpus | `smollm_subset_200MB.txt`, 209,715,200 bytes (200 MiB) |
| Larger corpus | `smollm_subset_1024MB.txt`, 1 GiB; its first 200 MiB are identical to the main corpus |
| Split | Every 10th 1 MiB block is validation: 20 blocks, 20,971,520 bytes. Earlier runs capped the file at 200,000,000 bytes (19 blocks, 180,077,056 training bytes); the first validation block is the same in both |
| 1 GB tables | Built from the 1 GiB file minus all 20 validation blocks (found at bytes 9,437,184 to 208,666,624 and removed) |
| Unit | Bytes; 256 possible outputs, no tokenizer |
| Transformer ("big") | GPT, context 256 bytes, d = 512, 8 layers, 8 heads, dropout 0.2: 25.6 M parameters alone, 26.1 M with the hard-input layer |
| Transformer ("small", early runs) | d = 384, 6 layers, 6 heads: about 11 M parameters |
| Training | AdamW (β 0.9/0.95, weight decay 0.1), learning rate 6e-4, 500 warmup steps, cosine decay to 10%, batch 64, bf16, gradient clip 1.0, 60,000 steps (about 2 passes over 180 MB) |
| Fine-tuning | From a trained checkpoint, 5,000 steps, learning rate 2e-4, 100 warmup steps |
| Teacher | Qwen/Qwen2.5-1.5B; 0.821 BPC on the bytes it labelled; 95% of training bytes labelled |
| Hardware | RTX 5090 (32 GB), Ryzen 9 9950X (16 cores), 64 GB DDR5, Windows |
| Metric | Bits per byte ("BPC") on validation, cross-entropy in base 2 |

**Measurement change on 6 Nov 2026.** Until then every score used the first 512 windows of 256 bytes, which is only the first 131 KB of one validation block. Scores now use 2,048 windows spread evenly over all 20 MB, and `--per_block` scores each 1 MB block separately. The old layout gave misleading results once (see Result 2), so numbers measured the old way are marked "old eval" and should only be compared with each other.

## Result 1: counted memory vs transformer alone

With the counted memory as input, the same 26 M transformer was 0.12–0.14 BPC better at every step and reached the alone model's best score about 2.3× sooner.

&#91;embedded content: training logs of big\_alone and big\_feat (26 M), val BPC every 500 steps, old eval\]

The alone run stopped early at step 33,000 (early stopping on a noisy score), so the comparison is at equal steps, not at the end. Re-scored with the spread validation, the two final checkpoints are 1.555 (alone, step 30,500) and 1.430 (memory, step 58,000).

The same pattern held at 11 M parameters (20,000 steps each, old eval):

| Setup (11 M) | Val BPC |
| --- | --- |
| Transformer alone | 1.880 |
| Counts added to the output (residual) | 1.917 |
| Residual + counts as input | 1.852 |
| Counts as input | 1.839 |
| + long contexts and word classes (MiniLM embeddings) | 1.713 |
| + teacher distillation (50 MB of labels) | 1.712 |

The gain at equal steps was about 0.17 BPC at 11 M and 0.12 at 26 M, so it shrinks slowly with model size. Lookups cost roughly 30% extra time per step.

## Result 2: plug-in memory, 180 MB → 1 GB

Rebuilding the tables from five times more text improved the already trained model by 0.054 BPC with no training at all; a short fine-tune added a little more.

All rows use the trained `big_feat` model (58,000 steps) and the spread validation (2,048 windows).

| Variant | Tables | Training after big\_feat | Val BPC |
| --- | --- | --- | --- |
| big\_feat as trained | 180 MB | none | 1.4299 |
| Control | 180 MB | 5,000 steps on the 200 MB text | 1.4234 |
| **Plug-in, no training** | 1 GB | none | **1.3759** |
| **Plug-in + fine-tune** (`ft1g`) | 1 GB | 5,000 steps on the 1 GB text (best at 4,500) | **1.3627** |

The tables alone gave 0.054; the same 5,000 extra training steps with the old tables gave 0.007. With the new tables, fine-tuning ends 0.061 below the control.

Every expert improved with more text:

| Expert | 180 MB tables | 1 GB tables | Change |
| --- | --- | --- | --- |
| ngram\_o2 | 3.0585 | 3.0561 | −0.002 |
| ngram (orders 1–5) | 1.9735 | 1.9246 | −0.049 |
| ngram\_long (8, 12, 16) | 1.8395 | 1.6854 | −0.154 |
| word | 2.0569 | 1.9346 | −0.122 |

Build cost: 23 minutes on CPU for 1 GB (1,386 s), 602.8 M table entries, roughly 8.7 GB at about 14.5 bytes per entry, all held in GPU memory during use.

**The same experiment first looked negative.** Measured with the old layout (first 131 KB only), the plug-in model scored 1.5615 vs 1.5445, and the fine-tune 1.5588. Spread over all validation blocks, both are clearly better. That start of the first block is not representative, and it is why the measurement was changed.

## Result 2, per validation block

&#91;embedded content: --mode eval --per\_block, big\_feat\_best.pt with big\_feat\_hard.pt and hard1g\_hard.pt, 64 windows per block\]

The gain does not come from a few lucky passages: every block improved, and the blocks that were hardest before are still the hardest. Each block is scored on only 64 windows, so single-block values are noisy; the pattern across all 20 is what counts.

## Result 3: teacher distillation

Distilling Qwen2.5-1.5B helped only when the teacher was used for all training text and weighted strongly, and then only by about 0.02–0.03 BPC.

| Run | Student | Teacher labels | Setting | Result |
| --- | --- | --- | --- | --- |
| all\_teach vs all\_feat | 11 M | 50 MB of 180 MB | half of the batches, α = 0.5 | 1.7115 vs 1.7129 (old eval): no measurable gain |
| big\_teach vs big\_feat | 26 M | all 180 MB | every batch, α = 0.8 | 0.016–0.029 lower at steps 10,000–33,000 (old eval), same direction at almost every eval |

`big_teach` stopped early at step 30,500, so its spread-eval score (1.4659) cannot be compared with `big_feat` at 58,000 steps (1.4299). It also carried the teacher table as an extra input, so the gain cannot be split between distillation and that table; the teacher table alone scores 2.493 BPC, far weaker than the other experts.

Why so small: the student is the bottleneck. Its cross-entropy against the teacher stayed near 1.3–1.4 bits while the teacher itself sits at 0.82, so an 11–26 M model cannot absorb what a 1.5 B model knows.

Labelling cost: about 35–77 KB/s on the 5090 (25 minutes for 50 MB); labels take 24 bytes per text byte (4.3 GB for 180 MB).

## Leak check

Copies of validation text elsewhere in the 1 GB can explain at most about 0.01 of the 0.054 BPC gain.

The validation blocks themselves are removed before counting. The remaining risk is duplicated content: the same article or paragraph appearing again elsewhere in the corpus, which the long-context expert would then recall. `leak_check.py` samples 5,000 random snippets of 64 and 256 bytes from validation and counts how many occur verbatim in each table text.

| Table text | Size | 64-byte snippets found | 256-byte snippets found |
| --- | --- | --- | --- |
| 200 MB file minus validation | 188.7 MB | 0.76% | 0.24% |
| 1 GB file minus validation | 1,052.8 MB | 1.56% | 0.42% |

A 256-byte verbatim match almost always means duplicated text; 64-byte matches also include stock phrases. Going from 180 MB to 1 GB adds 0.18 percentage points of 256-byte matches and 0.80 of 64-byte matches. Even if every such byte became free (saving the average of about 1.4 bits), that is at most about 0.0025 and 0.011 BPC, well below 0.054.

The checker was validated on Tiny Shakespeare: it found 0% in clean text and 7.2% when 7.1% of the validation text had been planted as copies.

## Insights and lessons learned

The memory works as information the transformer can choose to use, not as a model it has to correct.

**About the method**

1. **Input beats output.** Feeding the counts in as features beat adding them to the output (1.839 vs 1.852 at 11 M; the residual 26 M run, 1.917, was worse than the transformer alone). With the residual, the transformer has to spend capacity cancelling the counts wherever they are wrong.
2. **New kinds of evidence beat better smoothing.** Long contexts and word classes gave 0.13 BPC at 11 M. Absolute discounting instead of Witten-Bell made the counts worse at every discount tested.
3. **Memory and network can be separated.** The transformer learned how to read evidence, not the evidence itself, so better tables help it without retraining. This is the property that makes deletion and domain memory possible.
4. **Leave-one-out is essential.** Without it the experts look far better on training text than on new text, and the transformer learns to trust them too much.
5. **The gain shrinks with model size, slowly.** About 0.17 BPC at 11 M and 0.12 at 26 M at equal steps. Larger models are needed to see where it ends.

**About measuring**

1. **Measure on spread-out text.** 131 KB from one place reversed the sign of the main result. Every comparison now uses windows from all 20 validation blocks, with a per-block breakdown.
2. **Early stopping on a noisy score cuts runs short.** Five evals without improvement stopped two runs at step 33,000 that were still improving. The default is now 20 evals; the best checkpoint is saved either way.
3. **Validation text leaks easily.** The 1 GB corpus contains the 200 MB one, so its validation text had to be found and removed; leaving it in made experts look up to 1 BPC better in a small test.
4. **Compare at equal steps or equal time, never at "best".** Runs that stopped at different steps cannot be ranked by their best score.

## What did not work

Several reasonable ideas gave nothing or made things worse; they are listed so nobody repeats them blindly.

| Idea | Result | Likely reason |
| --- | --- | --- |
| Residual mode (counts added to the output) | 26 M: 1.917 vs 1.880 alone; the alone model overtook it after about 7,000 steps (old eval) | The transformer must cancel wrong counts instead of ignoring them |
| Absolute discounting instead of Witten-Bell | 2.41–2.49 vs 2.385 BPC for D = 0.5–0.9 (Tiny Shakespeare) | Real Kneser-Ney gains come from continuation counts, not the discount alone |
| Distillation with 50 MB of labels, half of the batches | No measurable gain at 11 M | Teacher signal diluted to about 25%, student too small |
| Teacher table as an expert | 2.493 BPC on its own | 1- and 3-byte contexts add little the counts don't already have |
| Long contexts on 1 MB of text | Count model 2.43 vs 2.38 without | Contexts seen twice are not predictive in tiny corpora; fine at 180 MB+ |
| GF(256) trunk as the language model | Hard 3.071 BPC vs trigram 2.428 | Additive readout over byte-valued features |
| Connect Four GF(256) policy | Loses to a 1-ply win/block rule | No lookahead and no detection of 4-cell patterns |

Suggestions reviewed and rejected (from an external review): bag-of-trigram hashing for long contexts (throws away word order; collisions with the 55-bit hash are already negligible), a BPE expert built by tokenizing the whole corpus up front (uses future bytes, so training would leak and generation could not reproduce it), and entropy or top-1 features (already derivable from the 256 log-probabilities the transformer receives).

## Limitations and threats to validity

The direction of the results is solid; the exact sizes need a test set, equal-step reruns and more seeds before they go into a paper.

- **No separate test set.** Validation was also used to pick the best checkpoint, which makes the reported scores slightly optimistic. Final numbers need text that never influenced any choice.
- **Partial validation.** 2,048 windows score about 524 KB of the 20 MB. The spread makes it representative, but final numbers should score all 20 MB (`--eval_windows 81920`).
- **One seed per configuration.** Run-to-run variation is unknown; evals wobble by about ±0.005 BPC.
- **Unequal training lengths.** `big_alone` and `big_teach` stopped at step 30,500, `big_feat` ran to 58,000. Equal-step comparisons exist only in the old eval.
- **One domain.** All text is English web text from one SmolLM mix; nothing yet shows the memory helps on other domains or languages.
- **Memory is not free.** The 1 GB hard file is about 8.7 GB, the 180 MB one about 2 GB, both held in GPU memory; lookups add roughly 30% time per step (estimated from undisturbed steps; several runs shared the GPU).
- **Duplicates.** Bounded at about 0.01 BPC by the leak check, but not zero.
- **BPC is not usefulness.** Generated text is fluent but not factual; no downstream task has been measured.
- **Implementation.** Everything is a research script in Python and PyTorch on Windows; nothing is optimised.

## Related work

Separating a lookup memory from a neural model is an active idea; what is new here is that the memory is counted, not learned, and is read by the transformer as input.

| Work | Memory | How it is combined | Relation to this project |
| --- | --- | --- | --- |
| [PAQ](https://en.wikipedia.org/wiki/PAQ) (Mahoney, from 2002) | Many context models: byte n-grams, words, sparse byte positions | A neural network mixes their bit predictions before arithmetic coding | The ancestor: our experts are PAQ-style contexts, with a transformer as the mixer |
| [kNN-LM](https://arxiv.org/abs/1911.00172v1) (2019) | Datastore of the LM's own hidden states | Linear interpolation with retrieved neighbours, no extra training | Same "swap the memory, keep the model" property; their memory needs the trained model to build, ours does not |
| [Infini-gram](https://arxiv.org/html/2401.17377v4) (2024) | Unbounded n-gram counts over up to a trillion tokens, via suffix arrays | Interpolated with neural LMs; up to 73% lower perplexity reported | Counted memory like ours, but combined at the output; suggests unbounded contexts as a next step |
| [Engram](https://arxiviq.substack.com/p/conditional-memory-via-scalable-lookup) (DeepSeek, Jan 2026) | Hashed n-gram embedding tables, learned in training | Gated into the residual stream at middle layers | Closest modern analogue; learned memory inside the network, vs our counted memory at the input |

Two differences are worth stating in a paper. First, our memory is built without any model, in minutes on a CPU, and can be edited by changing counts. Second, our results are measured on a 26 M byte-level model; the cited works operate at far larger scale.

## Next steps

First make the existing claims paper-proof, then test whether the memory transfers to new domains, then grow it.

**1. Make the numbers final (cheap, mostly evaluation)**

- [ ] Score the main checkpoints on all 20 MB of validation (`--eval_windows 81920 --per_block`)
- [ ] Create a separate test set that no choice ever used, e.g. 10 MB from the 1 GB file beyond the first 200 MB, removed from the tables like validation; rebuild the 1 GB tables once
- [ ] Rerun `big_alone` and `big_teach` to 60,000 steps (early stopping now waits 20 evals) so all runs compare at equal steps
- [ ] Second seed for `big_alone` and `big_feat`
- [ ] Measure clean time per step with and without the hard model, nothing else on the GPU

**2. Does the memory transfer? (the paper's most interesting question)**

- [ ] Domain plug-in: build tables from another domain (e.g. German text, code or a technical field), evaluate the unchanged `big_feat` on that domain's validation, with and without the domain tables
- [ ] Compare with a fine-tune on the same domain text: if the tables get most of the fine-tune's gain, knowledge can be added by counting
- [ ] Deletion demo: remove one document's counts and show its long-context recall disappears exactly

**3. Better memory, same transformer**

- [ ] Long contexts 16/32/64 instead of 8/12/16 (still three tables, so the trained model can be fine-tuned from `--init`)
- [ ] Document cache: counts from the current document's last 4–16 KB, beyond the 256-byte window
- [ ] Inject the experts again at a middle layer, with a learned gate (as in Engram)
- [ ] More text: 2–3 GB of tables needs a more compact table format (int32 offsets, smaller counts) to fit in 32 GB of GPU memory
- [ ] Skip-gram contexts and finer word classes (two levels, longer prefixes), low priority

**4. Only then**

- [ ] A larger transformer, to see whether the memory's gain keeps shrinking with size

## Handover

Three scripts reproduce everything; the trained models and tables live in `runs\` on the training PC.

**Scripts** (project folder `C:\Users\Chris4K\projects\ZeroFLops-paper`)

| Script | Purpose |
| --- | --- |
| `tg_train_hard.py` (= `hard_residual_lm.py`) | Builds hard models, trains and fine-tunes transformers, evaluates, generates text |
| `label_teacher.py` | Teacher LLM labels the training text with top-8 next-byte probabilities |
| `leak_check.py` | Measures how much validation text appears verbatim in table text |

**Artifacts in `runs\`** (`*_best.pt` = transformer, `*_hard.pt` = tables, `*.csv` = training curve)

| Name | What it is | Val BPC (spread eval) |
| --- | --- | --- |
| `big_alone_best.pt` | 26 M transformer, no memory, step 30,500 | 1.5550 |
| `big_feat_best.pt` + `big_feat_hard.pt` | 26 M + 180 MB memory, step 58,000 | 1.4299 |
| `big_teach_best.pt` + `big_teach_hard.pt` | + distillation and teacher table, step 30,500 | 1.4659 |
| `ft_ctrl_best.pt` | big\_feat + 5,000 steps, 180 MB memory | 1.4234 |
| `hard1g_hard.pt` | 1 GB memory, same word classes, validation removed (\~8.7 GB) | 1.3759 with big\_feat |
| `ft1g_best.pt` | big\_feat + 5,000 steps with the 1 GB memory | 1.3627 |
| `teacher_qwen\`, `teacher_full\` | Teacher labels for 50 MB / all 180 MB of training text | — |

**Key commands**

```powershell
# train: transformer + counted memory (builds the hard file first)
python tg_train_hard.py --data data\smollm_subset_200MB.txt --hard_feature --words --d 512 --layers 8 --heads 8 --steps 60000 --tag big_feat

# build bigger memory with the same word classes, validation removed
python tg_train_hard.py --mode hard --data data\smollm_subset_1024MB.txt --val_data data\smollm_subset_200MB.txt --words --classes_from runs\big_feat_hard.pt --tag hard1g

# plug it into the trained model, no training
python tg_train_hard.py --mode eval --ckpt runs\big_feat_best.pt --load_hard runs\hard1g_hard.pt --val_data data\smollm_subset_200MB.txt --per_block

# short fine-tune with the new memory
python tg_train_hard.py --data data\smollm_subset_1024MB.txt --val_data data\smollm_subset_200MB.txt --hard_feature --words --load_hard runs\hard1g_hard.pt --init runs\big_feat_best.pt --d 512 --layers 8 --heads 8 --steps 5000 --lr 5e-5 --warmup 100 --patience 0 --tag ft1g

# teacher labels, then distillation
python label_teacher.py --data data\smollm_subset_200MB.txt --label_bytes 180077056 --model Qwen/Qwen2.5-1.5B --out runs\teacher_full --trainer tg_train_hard.py
python tg_train_hard.py --data data\smollm_subset_200MB.txt --hard_feature --words --teacher runs\teacher_full --teacher_frac 1.0 --distill_alpha 0.8 --load_hard runs\big_feat_hard.pt --d 512 --layers 8 --heads 8 --steps 60000 --tag big_teach

# leak check, and text generation
python leak_check.py --val_data data\smollm_subset_200MB.txt --tables data\smollm_subset_200MB.txt data\smollm_subset_1024MB.txt --trainer tg_train_hard.py
python tg_train_hard.py --mode generate --ckpt runs\ft1g_best.pt --interactive
```

**Things to know**

- Use the same `--d/--layers/--heads/--ctx`, `--hard_feature` and the same kinds of experts whenever you load a model with a different hard file; the script refuses a mismatch.
- A hard file built with `--classes_from` keeps the word classes; without it, classes are recomputed and an old model cannot read them.
- `--eval_layout first --eval_windows 512` reproduces the old measurement, for comparing with older logs.
- RAM: a 1 GB build peaks at roughly 20–30 GB; check disk space before builds (save errors earlier came from that or from locked files, now retried by `safe_save`).
- The 1 GB fine-tune used `--lr 2e-4`; `5e-5` is recommended to avoid the initial jump.

## Sources

All BPC numbers come from the training and evaluation logs of the runs listed in Handover (Oct–Nov 2026). External works:

- [Ckal/connect-four-gf256](https://github.com/Ckal/connect-four-gf256): GF(256) model, Connect Four results, language-model baseline numbers
- [PAQ](https://en.wikipedia.org/wiki/PAQ), Wikipedia
- [Generalization through Memorization: Nearest Neighbor Language Models](https://arxiv.org/abs/1911.00172v1) (kNN-LM), arXiv 1911.00172
- [Infini-gram: Scaling Unbounded n-gram Language Models to a Trillion Tokens](https://arxiv.org/html/2401.17377v4), arXiv 2401.17377
- [Conditional Memory via Scalable Lookup](https://arxiviq.substack.com/p/conditional-memory-via-scalable-lookup) (DeepSeek Engram), paper summary
