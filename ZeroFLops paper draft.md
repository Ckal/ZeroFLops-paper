# Counted Memory, Learned Trust: A Small Byte-Level Language Model Whose Knowledge Can Be Swapped, Grown and Partly Deleted

Dec 2, 2026 · @Christof

## Abstract

We train a small byte-level transformer (27.2M parameters) that reads a *counted* memory as input: n-gram tables, word tables and caches built from the training text without gradients, in minutes. Through a per-position gate, the transformer learns at every byte which memory to trust; this gate adds 7,000 parameters and is the largest single improvement we found. Trained only on enwik8, the model reaches **1.0076 bits per byte on the test set, and 0.9740 with dynamic evaluation**, better than our earlier 39.5M model and than published Transformer-XL models of 41M and 88M parameters.

**Update.** Gold, the same 27.2M-parameter model trained for 800,000 steps with silver as its teacher, reaches **0.9920 bits per byte** on the enwik8 test set and **0.9607** with dynamic evaluation.

Because the knowledge sits in counts, it can be changed without retraining. With the transformer frozen:

- A memory counted from entirely different Wikipedia articles costs only +0.002 bits per byte.
- Growing the memory from 90 MB to 390 MB of text improves the test score by 0.033, about as much as doubling the training.
- Counting 90 MB of web text teaches the frozen model that kind of text, improving it there by 0.050.
- Deleting a training slice's counts removes about half of the model's advantage on that slice; the rest is measurably held in the weights. Text that the weights never see is fully removable, at a measured cost.

We report all costs and failures alongside, from about 70 controlled two-seed experiments on one consumer GPU.

## 1 Introduction

A language model spends much of its capacity storing facts that could simply be counted: which byte follows a context, which words repeat in an article, which phrase continues a name. Counting is cheap and exact, and counts can be added or removed at any time. Gradient-trained weights are the opposite: expensive to change, and what they store cannot be cleanly taken out.

We ask a narrow question on a standard benchmark: **if a small transformer is given a counted memory, does it still need to learn the facts, or only how to use them?** And if it only learns how to use them, can the knowledge then be swapped, grown or deleted without touching the weights?

Our setting is enwik8, the first 100 MB of an English Wikipedia dump, measured in bits per byte. We keep the benchmark's rule: only the enwik8 training text is used, with no outside data and no pretrained models. The exception is Section 6, which deliberately mounts other text and is reported separately.

Contributions:

1. **A counted memory with learned, per-position trust.** Six counted experts feed a 27.2M-parameter byte transformer. A gate re-adds each memory late in the network with a weight that depends on the current state, so the model can decide at every byte whom to trust. At 7,000 parameters it is worth more than 12M extra parameters of depth.
2. **A tested recipe.** From about 70 two-seed A/B experiments we keep what wins, report what fails, and separate gains that only come from extra compute. The result is 1.0076 bits per byte on the enwik8 test (0.9740 with dynamic evaluation) with 31% fewer parameters than our previous model.
3. **A look inside.** Gate traces, gate switch-off tests, causal tracing and a Jacobian lens show where the model uses which memory, how a copy is executed, and how predicting several bytes ahead creates planning in the middle layers.
4. **A knowledge test with a frozen transformer.** We swap, grow, re-target and delete the memory without retraining, and measure in bits per byte how much knowledge lives in the counts and how much in the weights.

This is the work of one independent developer on a single consumer GPU, with AI assistance (Section 9). We aim for careful measurement rather than a record, and state every number with how it was obtained.

## 2 Method

The model has two parts: a counted memory that is never trained, and a transformer that reads it (Figure 1).

### 2.1 The counted memory

Six experts each give a distribution over the next byte; most also give the counts behind it.

| Expert | Context | Built from |
| --- | --- | --- |
| n-gram, short | the last 2 bytes | training text |
| n-gram | the last 1–6 bytes, interpolated | training text |
| n-gram, long | the last 8, 12 or 16 bytes, hashed | training text |
| word | the word so far + the classes of the previous words | training text, 254 classes with meaning sub-classes |
| document cache | the last 2–24 bytes, matched in the last 8 KB of the current text | text read so far |
| class cache | like the cache, over word classes | text read so far |

The tables are counted once (a few minutes for 90 MB). On training positions every table leaves out the position's own byte (leave-one-out), so the transformer never learns to trust a count that contains the answer. The caches only see text before the predicted byte.

Two further inputs, the **senses**, describe the situation rather than predict: structure facts (depth inside templates, links and tables; line kind; distance to the line start; open quotes) and a scoreboard (for each expert, its mean bits and how often its first choice was right over the last 4, 16 and 64 bytes). Their first version was about ten times quieter than the other inputs and showed no effect; scaled like the rest, they help (Section 4).

### 2.2 How the memory enters the transformer

The transformer is a byte-level decoder with 8 blocks, width 512, 8 heads, rotary positions, RMSNorm, and a 512-byte window. Each expert's log-probabilities (clamped at −16 and scaled to \[−1, 0\]) and the count statistics form the memory input. It is projected and added to the byte embedding, one projection block per input group *k*, giving a contribution Pₖ at every position.

**Per-position gate.** The same contributions are added again before the last two blocks and at the output, each with a weight that depends on the current state h:

```latex
h \leftarrow h + \sum_k \big(g_{jk} + \tanh(w_{jk}^\top \mathrm{LN}(h))\big)\, P_k
```

Here j is the gate point, gⱼₖ a learned number and wⱼₖ a learned vector. Both start at zero, so training starts exactly from the model without them. The gate lets the model trust the cache where the cache is sure and ignore it elsewhere. It adds about 7,000 parameters.

**Output mixer.** At the output, each expert's own log-probabilities are added to the transformer's logits with weights computed from the final state, again starting at zero:

```latex
\text{logits} \leftarrow \text{logits} + \sum_i v_i(z)\, \log p_i
```

### 2.3 Training recipe

- **Predict ahead:** three extra heads predict the bytes 2, 3 and 4 ahead from the final state (weight 0.3; used only in training).
- **Short windows first:** windows of 64, 128 and 256 bytes during the first 5–10% of training, with the same bytes per step.
- **Memory dropout:** 5% of windows get a weakened memory (no long contexts, only 2-byte contexts, empty tables, or no cache), so the transformer cannot rely on the tables alone.
- **Averaged weights:** validation and the saved model use an exponential average of the weights (decay 0.999).
- **Weight decay** 0.1 on matrices only, not on norm gains, biases or gate numbers.

&#91;image: Figure 1: the counted memory (left), the transformer (middle) and the per-byte gates that re-add the memory late in the network\]

*Figure 1. The counted memory (left) is built without gradients; the transformer (middle) reads it at the input and again through per-position gates before the last blocks and at the output.*

## 3 Experimental setup

**Data.** enwik8 with the standard split: the first 90 MB for training, the next 5 MB for validation, the last 5 MB for the test. Tables and the transformer use only the training text. The test text was never used for any choice.

**Scoring.** Bits per byte over every test byte, with overlapping 512-byte windows so that each byte has context. Loss in nats is bits × 0.693; perplexity per byte is 2^bits.

**Dynamic evaluation.** The model takes one small step after each scored window, with step sizes from the training-gradient mean squares (rms, decay toward the trained weights 0.002). It learns only from bytes already scored. The step size was chosen on 500 KB of validation text (5e-6 best, from 5e-6, 1e-5 and 2e-5) and applied once to the test.

**Short A/B tests.** Ideas were screened with 20,000-step runs (8 layers, about 25 minutes each), validation set. Every round ran its base with two seeds; an idea counted as a win only if two seeds both beat the base by more than twice the base's seed spread (at least 0.002). Ideas that cost extra compute were compared with a base given the same compute as more steps.

**Long-run conditions.** Because a 400k-step run reads the 90 MB about 73 times, we also tested ideas in a regime where more steps no longer help: 5 MB of text read about 65 times, dropout 0.3 (checked: doubling the steps there gained only 0.001).

**Long runs.** 400,000 steps, batch 32 × 512 bytes, learning rate 4e-4 with cosine decay, dropout 0.3: about 8.6 hours on one RTX 5090.

**The knowledge test.** The trained transformer is frozen. Only the counted memory is rebuilt from different text (with the same word classes) and the model is scored again. Building a table takes 1–6 minutes, scoring 5 MB a few minutes.

## 4 Results on enwik8

### 4.1 Long runs

The final model ("silver") reaches **1.0076 bits per byte on the test set and 0.9740 with dynamic evaluation**, with 27.2M parameters. It beats our earlier 12-layer model with 31% fewer parameters.

| Model | Memory | Parameters | Steps | Test | + dynamic evaluation |
| --- | --- | --- | --- | --- | --- |
| Ours, no memory | none | 86.3M | 250k | 1.0750 | 0.9990 |
| Ours, earlier recipe | counted | 86.3M | 250k | 1.0270 | 0.9756 |
| Ours, earlier recipe | counted | 39.5M | 400k | 1.0176 | 0.9795 |
| **Ours, final recipe (silver)** | counted | **27.2M** | 400k | **1.0076** | **0.9740** |
| Transformer-XL | none | 41M |  | 1.06 |  |
| Transformer-XL | none | 88M |  | 1.03 |  |
| Adaptive Span | none | 39M |  | 1.02 |  |
| Expire-Span | none | 38M |  | 0.99 |  |
| Transformer-LS | none | 44M |  | 0.99 |  |
| Feedback Transformer | none | 77M |  | 0.96 |  |
| Transformer-XL | none | 277M |  | 0.99 | 0.94 |

The comparison is not like for like: our models use counted tables of about 1 GB in addition to their parameters (114M table entries), so they belong with memory-augmented and test-time-adapted models. Our claim is about training compute and editability, not about storage. With memory, a larger transformer barely helps: 2.2× the parameters and twice the window gave about 0.001 once the step difference is accounted for, against 0.030 without memory.

**Gold.** Doubling the run to 800,000 steps, with the w6lm1 tables (long contexts kept when seen once) and silver as its teacher, gives 0.9920 on test (every byte; 1.0127 on validation) and 0.9607 with dynamic evaluation (rms, learning rate 5e-6), against silver's 1.0076 and 0.9740. Next byte right: 79.6%; first letters of words: 2.852 bits. Validation moved only from 1.0355 to 1.0347 over the last 150,000 steps while training reached 0.977, so at 27M parameters the transformer is saturated. For comparison, Transformer-XL with 277M parameters reports 0.99, and 0.94 with dynamic evaluation; our numbers come with the counted tables beside the 27M parameters.

### 4.2 What each idea contributed

The short tests started from 1.2014 (validation, 20k steps) and ended at 1.1250. Gains that cost no extra compute:

| Idea | Gain |
| --- | --- |
| Per-position gate | −0.020 |
| Predict ahead (bytes 2–4) | −0.011 |
| Memory re-added late through a gate | −0.010 |
| Output mixer | −0.009 |
| Keep long contexts seen only once | −0.007 |
| Short windows first | −0.006 |
| Averaged weights | −0.005 |
| Senses (correctly scaled) | −0.005 |
| Class cache | −0.004 |
| Gate also before block 7 | −0.004 |
| Byte contexts up to 6 | −0.003 |
| Meaning classes (vs. random classes: −0.001) | −0.002 |

The gains are largely additive. No effect: a longer cache (48-byte contexts, 16 kept matches, 16 KB history), longer table contexts (32 bytes), recency-weighted caches, word identity for the 20,000 most frequent words, grammar tags from an outside tagger, and the first, too-quiet version of the senses. Adding the memory at layers 2, 4 and 6 through new projections hurt (+0.028).

### 4.3 Compute is better spent on steps

At the same extra compute (1.5×), 30k steps reached 1.1455, 12 layers 1.1565, and running layers 2–5 twice 1.1570. Under long-run conditions the loop got worse (+0.015) and 12 layers too (+0.009, one seed), while averaged weights (−0.044) and learning from finished models as teachers (−0.068, at about 1.7× compute) helped much more than in short training. The per-position gate held up (−0.035; with senses −0.044). We therefore kept 8 layers and no loop.

## 5 Inside the model

The model leans on the memory for facts and uses its layers to decide whom to trust, to copy, and to plan ahead. All numbers in this section are on validation text.

**A global workspace.** A companion study, Doc, runs the J-lens and J-space measurements of Anthropic's 2026 workspace paper on silver and gold. The workspace holds 4-7% of the middle-layer variance; removing it costs first letters +0.075 bits per byte and copyable bytes only +0.025, while random directions removing the same amount cost about 0.00. In memory-free models both kinds suffer equally, so the counted memory is what moves copying out of the workspace.

**The memory carries much of the load.** Removing parts of silver's memory without retraining (validation windows, 1.0520 as trained):

| Removed | Cost |
| --- | --- |
| document cache | +0.070 |
| long contexts (8+ bytes) | +0.023 |
| word expert | +0.017 |
| class cache | +0.005 |
| all tables (unigram only) | +0.202 |

With all tables emptied, silver (1.254) is worse than a model trained without any memory (1.192). The weights have handed knowledge to the tables instead of storing it themselves.

**Whom it trusts, byte by byte.** Gate traces under real text show the trust moving with the text. In a 20k-step model, the late gate for the document cache is 1.00 when the cache gives over 90% to one byte, and 0.49 otherwise. The long-context gate is highest inside known phrases and drops where a new line or a new name starts. Switching single gates off in silver shows which do real work:

| Gate | Cost when switched off |
| --- | --- |
| 2-byte n-gram at the output (a *negative* gate: a learned correction of the short-context guess) | +0.053 |
| structure sense before block 7 | +0.012 |
| count statistics before block 7 | +0.009 |
| cache statistics before block 7 | +0.007 |
| long contexts before block 8 | +0.005 |
| class cache at the output | +0.005 |

The senses matter more after long training: in the 20k-step model their gates were worth +0.002 to +0.003, in silver the structure sense alone is worth +0.012.

**How a copy happens.** In "…the river in Paris is the Seine. …the river in Paris is the S", copying one state from a clean run into a corrupted one restores the answer "eine" mainly through the earlier letter "i" of "Seine" in layers 2–4 (43–48% each). In a 20k-step model the same circuit sat in layers 4–5; longer training moves it earlier.

**Planning ahead.** Reading every layer with the model's own trained heads, the information about the byte after next is negative up to layer 4 and grows from layer 5 (0.45 bits) to the final state (3.90 bits); four bytes ahead it reaches 2.74 bits. With a Jacobian lens (a cruder instrument, so only roughly comparable), a model trained without predicting ahead showed at most 0.19 bits about the byte after next, against 2.5 bits in a model trained with it.

**Where the remaining bits are.**

- First letters of words carry 42% of the remaining loss.
- Bytes where the tables are unsure and wrong carry about 66%.
- Of the bytes silver predicts with under one bit, 93% were already predicted confidently by a table.
- Against our earlier 39.5M model, silver gained on words new to the article (new names 0.26 bits per word, new numbers 0.32, unknown words 0.37) and not on words already seen, where copying was already near perfect.

## 6 The knowledge test

With the transformer frozen, the counted memory can be swapped at almost no cost, grown for steady gains, pointed at a new kind of text, and about half of a slice's knowledge can be deleted. All results use silver unless stated, scored on every byte.

### 6.1 Swap

A memory counted from 90 MB of *other* Wikipedia articles (enwik9 from byte 101M onward, none of enwik8) gives 1.0101 on the enwik8 test, against 1.0076 with the memory the model was trained with. The transformer has learned a general way to read a memory, not one particular table.

### 6.2 Grow

&#91;embedded content: Silver, frozen; enwik8 test, every byte; memories rebuilt with the same word classes\]

Each doubling of the memory improves the frozen model by roughly 0.015–0.03 bits per byte, shrinking slowly. A starved memory hurts: with only 5 MB of counts the model scores 1.121, worse than with its own 90 MB. With 390 MB of memory and dynamic evaluation the frozen 27.2M model reaches **0.9423**, about the level of Transformer-XL 277M with dynamic evaluation (0.94). This uses text outside enwik8, so it is not an enwik8 benchmark result. A leak check found 0.26% of 256-byte test snippets (2.53% of 64-byte ones) verbatim in the added text, mostly repeated Wikipedia boilerplate.

### 6.3 A new kind of text

We scored 2 MB of held-out web text (the end of a 200 MB web-text sample) with three memories:

| Memory counted from | Web text, bits per byte |
| --- | --- |
| enwik8 training text (as trained) | 1.3466 |
| 90 MB of web text only | 1.3189 |
| enwik8 + 90 MB of web text | **1.2971** |

Counting web text teaches the frozen Wikipedia model that kind of text: −0.050, without one training step. The word classes stay the enwik8 ones, so words new to enwik8 share one class; better classes would likely help.

### 6.4 Delete

We removed a 5 MB slice S of the training text from the tables and scored S again. When S is scored with tables that contain it, each byte's own count is left out (as in training); otherwise the byte would partly find itself.

| Slice | S with full tables | S with S deleted from the tables | New text (test) | Held by the table |
| --- | --- | --- | --- | --- |
| 40–45 MB | 0.8999 | 0.9496 | 1.0076 | 46% |
| 70–75 MB | 0.8786 | 0.9469 | 1.0076 | 53% |

Deleting the counts removes about half of silver's advantage on a slice it was trained on; the other half is held in the weights. Weights memorize more with longer training: a 20k-step model kept only 18% of its advantage in the weights.

### 6.5 Private memory

Text that the weights never see can be removed completely. We trained 20k-step models whose weights see only the first part of the training text, while the tables count all of it:

| Weights see | Validation | Cost |
| --- | --- | --- |
| all 90 MB | 1.1330 |  |
| first 45 MB | 1.1465 | +0.0135 |
| first 22.5 MB | 1.1816 | +0.049 |
| first 9 MB | 1.2568 | +0.124 |

For the half model, deleting a slice it never saw removes all of its advantage there. Keeping half of the text out of the weights costs 0.0135 in this short test; the cost at full training length is still open.

## 7 Related work

Our work combines three established lines: mixing count-based and neural predictors, memory outside the weights, and adapting at test time. The new parts are a learned per-position trust over counted experts inside a small transformer, and a bit-priced test of what lives in counts versus weights.

**Mixing predictors.** Context-mixing compressors such as PAQ and cmix combine hundreds of counted context models with learned, context-dependent mixers; NNCP compresses with a transformer that keeps learning. Our per-position gate and output mixer are a neural version of such a mixer inside the network. Interpolating n-gram and neural models is older still; infini-gram (Liu et al., 2024) counts n-grams of any length with suffix arrays over very large corpora.

**Memory outside the weights.** The continuous cache (Grave et al., 2017), kNN-LM (Khandelwal et al., 2020) and RETRO (Borgeaud et al., 2022) store text or hidden states in a datastore that can be changed without retraining; kNN-LM datastores have also been extended with new-domain data. Our memory differs in kind: plain counts, no stored model states, built in minutes from text alone. Transformer-XL (Dai et al., 2019), Adaptive Span, Expire-Span, Transformer-LS and the Feedback Transformer extend the context instead.

**Training and test-time ideas we reuse.** Dynamic evaluation (Krause et al., 2018, 2019); multi-token prediction (Gloeckle et al., 2024); weight averaging; short-sequence warm-up; born-again distillation from one's own models (Furlanello et al., 2018). The open NanoGPT speedrun (modded-nanogpt) independently uses hashed bigram and trigram embeddings, multi-token prediction, window warm-up and weight averaging.

**Forgetting and memorization.** Machine unlearning (for example Bourtoule et al., 2021) removes training data from a model, usually by retraining parts of it; memorization studies measure what models store verbatim (Carlini et al., 2021). Our deletion test measures, in bits per byte, how much knowledge a counted memory holds and how much leaks into the weights.

**To verify before submission** (named by an AI reviewer, not yet checked by us): "Adaptation Approaches for Nearest Neighbor Language Models" (Bhardwaj, Polovets, Sunkara, Findings of ACL 2023); Neurocache (Safaya and Yuret, NAACL 2024); "Auditing Forgetting in Limited Memory Language Models" (2026); work on auditable erasure of retrieval memories. All references need full citations and a check that each statement above matches the paper.

## 8 Limitations

- **Storage.** The tables for 90 MB hold 114M entries (about 1 GB); for 390 MB of text several GB. The memory does not grow forever: on a 32 GB GPU about 2 GB of text is the practical limit with the current format. Smaller counts and pruning are untested.
- **One benchmark, one kind of text.** All training is on Wikipedia. The web-text result (Section 6.3) is the only check on another kind of text, and it was scored with Wikipedia word classes.
- **Short tests guide long runs.** Most ideas were selected with 20k-step runs; we checked the key ones under long-run conditions, but some gains may shrink at full length. The long runs have one seed each.
- **Statistics.** Two seeds per short test with a spread-based threshold is a screening rule, not a significance test. Paired, document-level uncertainty intervals are still to be added for the main tables.
- **Extra text.** Results with enwik9 memory (Sections 6.1 and 6.2, including 0.9423) use text outside the enwik8 rules and must not be read as enwik8 benchmark results. A small share of verbatim overlap with the test text exists (0.26% of 256-byte snippets).
- **Deletion is partial.** For a model trained on the deleted text, about half of its advantage remains in the weights. Full deletion requires keeping the text out of the weights, which costs accuracy.
- **The difficulty of a slice.** Two 5 MB pieces of Wikipedia differ in difficulty by a few hundredths of a bit; our deletion numbers come from two slices.
- **Costs not yet reported in full:** inference speed, memory lookup time and peak GPU memory.

## 9 Conclusion

A small transformer that reads a counted memory does not need to store what can be counted; it needs to learn whom to trust. A per-position gate of 7,000 parameters was our largest single gain. The resulting 27.2M-parameter model reaches 1.0076 bits per byte on enwik8 (0.9740 with dynamic evaluation) on one consumer GPU.

Because much of its knowledge sits in counts, that knowledge can be handled without training:

- swapped for a memory from other articles at almost no cost;
- grown for steady gains (0.9747 with 390 MB of text);
- pointed at a new kind of text (−0.050 on web text);
- about half deleted, and fully deleted for text the weights never saw.

What a model knows and how it uses that knowledge can be partly separated, and the separation can be measured in bits.

Next steps: a memory that retrieves related articles rather than more of the same text; a test of how the gate reacts to a memory that is confident and wrong; smaller table formats; and the cost of private memory at full training length.

**Code and data.** Code, experiment lists and results: github.com/Ckal/ZeroFLops-paper. Models: huggingface.co/Chris4K/zeroflops-enwik8-lm.

**AI assistance.** The experiments were designed, run and checked by the author. Code, analysis and this text were written with substantial help from AI assistants (Anthropic's Claude, with feedback from other models). All numbers come from runs on the author's hardware; the author takes responsibility for them.

## Appendix: settings and commands

| Setting | Value |
| --- | --- |
| Transformer | 8 blocks, width 512, 8 heads, RoPE, RMSNorm, window 512 bytes, 27.2M parameters |
| Tables | n-gram up to 6 bytes; long contexts 8/12/16 bytes (kept when seen ≥ 2 times; ≥ 1 was better in short tests and is used for the next run); word classes 254 with meaning sub-classes; the 2,000 most frequent words keep their own sub-class |
| Caches | contexts 2, 3, 4, 5, 6, 8, 10, 12, 16, 24 bytes; last 8,192 bytes; 8 kept matches; class cache |
| Gates | before blocks 7 and 8 and at the output, per position; output mixer |
| Training | 400,000 steps, batch 32 × 512 bytes, learning rate 4e-4 (cosine to 10%), warm-up 2,000, dropout 0.3, weight decay 0.1 on matrices only |
| Extras | predict ahead 4 bytes (weight 0.3); short windows 64/128/256 for the first 5%; memory dropout 5%; averaged weights 0.999 |
| Dynamic evaluation | rms step sizes from 1,000 training windows, lr 5e-6, decay 0.002, one step per window |
| Hardware | one RTX 5090; 8.6 hours for 400k steps; tables 1–6 minutes |

Build the tables:

```
python hard_residual_lm.py --mode hard --data data/enwik8.train --val_file data/enwik8.valid --words --fine_classes --sub_source wide --cache --order 6 --sample 0 --out runs --tag ab_word6
```

Train silver:

```
python hard_residual_lm.py --data data/enwik8.train --val_file data/enwik8.valid --test_file data/enwik8.test --load_hard runs/ab_word6_hard.pt --d 512 --layers 8 --heads 8 --ctx 512 --batch 32 --steps 400000 --lr 0.0004 --warmup 2000 --dropout 0.3 --rope --arch modern --hard_feature --words --cache --cache_keep 8 --doc_hist 8192 --cache_orders 2,3,4,5,6,8,10,12,16,24 --class_cache 1 --senses 1 --mem_drop 0.05 --ctx_warmup 64,128,256 --ctx_warmup_frac 0.05 --inject 6,7,8 --inject_mode gate --gate_pos 1 --out_mix 1 --mtp 4 --ema 0.999 --wd_skip_1d 1 --eval_every 5000 --save_every 1 --patience 0 --slide_eval --sample 0 --tag silver --out runs
```

Score with dynamic evaluation:

```
python hard_residual_lm.py --mode eval --ckpt runs/silver_best.pt --val_file data/enwik8.valid --test_file data/enwik8.test --data data/enwik8.train --slide_eval --dyn_mode rms --dyn_lr 5e-6
```

The knowledge test (Section 6):

```
python knowledge_test.py --ckpt runs/silver_best.pt --extra_file data/enwik9 --extra_skip 101000000 --extra_mb 300
python knowledge_test.py --ckpt runs/silver_best.pt --slice_at 70
python knowledge_test.py --ckpt runs/silver_best.pt --domain_file data/smollm_subset_200MB.txt
```

The A/B rounds: `python ab.py <list>.txt --folder <folder> --prefix <prefix>` with the lists experiments.txt, r10.txt to r13.txt, dl.txt and dl2.txt.
