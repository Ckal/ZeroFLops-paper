# Inside the memory model: findings

Nov 22, 2026 · @Christof

## Summary

A 39.5M-parameter byte model with counted memory scores **0.9795 bits per byte on the enwik8 test** when it keeps learning while it reads, and 1.0176 without. That puts it among the best published models of its size; the memory tables hold another 82M entries that are not parameters.

Looking inside showed what the memory does and what is still missing:

- **The memory is a copying and recall aid.** It helps most with words and phrases seen before, in the article or in training. For words that are new to the article it saves almost nothing.
- **The memory changes how the layers work.** The model starts with the tables' answer, uses its first layer to look far back, and only works out local facts (inside a link, inside a name) in layers 2 to 7.
- **Two facts neither model knows:** whether it is inside a {{template}}, and what kind of line it is on. These are measured gaps.
- **What comes next is decided late and weakly.** The type of the next word (noun, verb, ...) is known only in the last layers, though already better than a simple grammar table could tell.
- **Half of all bits go to words new to the article.** Simple topic statistics ("the text is about cats") barely help there. That needs knowledge, which points to the scaling stage.

## Results so far

Both memory models are under 1.00 on the enwik8 test when they learn while reading. Bits per byte, lower is better; "learning while reading" means the model takes a small training step on each piece of test text right after it has been scored on it (dynamic evaluation).

| Model | Parameters | Test | Test, learning while reading |
| --- | --- | --- | --- |
| ours, with memory, long training (e8l) | 39.5M | 1.0176 | **0.9795** |
| ours, with memory (e8b) | 86.3M | 1.0270 | **0.9756** |
| ours, without memory (e8b\_alone) | 85.3M | 1.0750 | 0.9990 |
| ours, without memory (e8f\_alone) | 38.8M | 1.105 |  |
| Transformer-XL | 41M | 1.06 |  |
| Adaptive Span | 39M | 1.02 |  |
| Expire-Span, Transformer-LS | 38M, 44M | 0.99 |  |
| Transformer-XL | 88M | 1.03 |  |
| Transformer-XL | 277M | 0.99 | 0.94 |

- **Longer training beat a bigger model.** 400,000 steps with dropout 0.3 took the 39.5M model from 1.0334 to 1.0176, past our own 86M model.
- **The memory matters less once the model learns while reading.** At 86M it is worth 0.048 normally, but only 0.023 with learning while reading. Both pick up what the current text repeats.
- **The tables hold 82M entries.** They must be reported next to the parameter count in every comparison.
- The step size for learning while reading was chosen on validation text (rms, 1e-5 for e8l, 5e-6 for e8b), never on the test text.

Published numbers from the [enwik8 leaderboard](https://www.sota2.com/research/sota/character-level-language-modeling-on-enwik8-test) and the papers on [Expire-Span](https://arxiv.org/html/2105.06548v1) and [Adaptive Span](https://arxiv.org/pdf/1905.07799).

## How the memory enters the model

The memory enters at exactly one point: added to each byte's input before layer 1. Everything after that is the transformer deciding how much to trust it.

1. For every position, each counted table is asked: "after these last bytes, what came next before?" The tables are byte contexts of 2 to 5 bytes, long contexts of 8 to 24 bytes, the word expert (classes of the last one or two words), and the document cache (the last 8,192 bytes of this text).
2. Each table answers with a full guess over all 256 bytes, plus how much evidence it has (how often the context was seen).
3. All guesses and evidence counts pass through one small layer and are added to the byte's input.
4. The 12 layers then read this, look back over the last 512 bytes, and produce the final guess.

Switching parts off afterwards (no retraining) shows what each part is worth on validation text:

| Switched off | Cost in bits per byte |
| --- | --- |
| all tables (frequency only) | +0.230 |
| document cache | +0.098 |
| long contexts (8+ bytes) | +0.042 |
| word expert | +0.013 |

With all tables switched off, the memory model is 0.10 worse than the plain model. It has handed that knowledge to the tables instead of keeping it in its own weights: the "freed space" in action.

## What the layers do

The two models use their 12 layers in a different order: the plain model reads first and thinks later, the memory model starts with the tables' answer and reads later.

&#91;embedded content: analyze.py, section 5 · e8l (memory) and e8f\_alone (plain) on 1,024 windows of enwik8 validation text\]

Think of each position as having a notepad of 512 numbers. Every layer reads it and adds something; only the last layer turns it into a guess.

- **The plain model reads in layer 1.** 30% of its attention goes to the byte directly before, the average look-back is 27 bytes, and the probe finds "inside a link" and "inside a name" there already. From layer 5 on, about half its attention goes 256 to 511 bytes back.
- **The memory model looks far back in layer 1** (184 bytes on average, 62% beyond 128 bytes). The tables already deliver what the next byte probably is, so it spends its first layer on distant context, and works out the local facts in layers 2 to 7.
- **The flat stretch of the blue line is not idle time.** Middle layers write in a form only the later layers use; the forced read-out cannot translate it into letters. Their hidden states resemble nothing in the plain model (similarity 0.04 to 0.14 for layers 6 to 11), while the memory model's first layers resemble the plain model's last (about 0.55).
- **Layers 10 to 12 make the decision.** Most of the improvement happens there in both models, and the probe shows the next word's type appears only there.

## What the model knows and what it lacks

The model reads most local facts by itself; two facts about page structure are missing in both models. For each layer a tiny reader was trained to answer one question from the hidden state alone (`probe_layers.py`). "Known" runs from 0% (no better than always guessing the most common answer) to 100% (always right).

| Fact | Memory model: first / best layer | Plain model: first / best layer | Verdict |
| --- | --- | --- | --- |
| inside a \[\[link\]\] | 49% at L2, 90% at L10 | 76% at L1, 88% at L4 | known |
| inside a name | 78% at L2, 91% at L7 | 91% at L1, 95% at L2 | known |
| a word starts next | 80%, from L1 | 77% at L1, 82% at L12 | known |
| kind of next byte | 58% at L0, 70% at L12 | 40% at L1, 68% at L12 | known |
| copying from earlier would work | 68% at L0, then falls to 58% | at most 10% | only the memory model, from the cache |
| word type now (noun, verb, ...) | 50% at L2, 64% at L7 | 50% at L1, 62% at L10 | known |
| **word type of the next word** | 24% until L7, 39% at L12 | 35% at L12 | **weak, decided late** |
| **inside a {{template}}** | never above 0% | at most 9% | **missing** |
| **kind of line** (list, heading, table) | at most 35% | at most 45% | **missing** |

- **Template and line kind are decided far back,** often thousands of bytes before the window. The tables see 24 bytes and the transformer 512, so neither can know. A small state machine that follows brackets and line starts over the whole document would supply both.
- **The next word's type is the main weakness in grammar.** A counted table over the types of the last 1 to 3 words reaches only 13%, 20% and 21%, well below the model's 39%. So a grammar table as input would add nothing; the model already knows more than word types alone can tell. What it lacks there is sense, not grammar rules.
- The word types come from the NLTK tagger, which makes mistakes on wiki markup. The numbers are a fair comparison between models, but not exact.

## Where the bits go

Half of all bits are spent on words that have not yet appeared in the article, and there the memory saves almost nothing. Measured word by word with `errors.py` on 19,687 words of validation text.

| Kind of word | Share of words | Share of all bits | Bits per word | Memory saves per word |
| --- | --- | --- | --- | --- |
| new content words (common, medium, rare, unknown) | 24% | 34% | 6.2 to 20.3 | 0.00 to 0.16 (unknown: 2.0) |
| new names | 9% | 14% | 10.4 | 0.71 |
| new numbers | 3% | 3% | 7.9 | 0.39 |
| words seen earlier in the article | 63% | 31% | 2.7 to 9.2 | 0.12 to 5.16 |
| spaces, punctuation, markup |  | 17% |  |  |

- **The memory is a copying aid.** It saves 1.5 bits per repeated name, 1.7 per repeated rare word and 5.2 per repeated unknown word, but 0.00 per new medium or rare word.
- **Small words cost 10% of all bits.** "the" alone appears 1,148 times at 2.05 bits each (1.75% of all bits), followed by "and", "in", "of", "a", "to". Choosing "in" or "on", "the" or "a" is a sentence decision; the memory helps there by 0.12 bits per word.
- **The hardest single words cannot be predicted by anyone:** web addresses, Old Norse and Icelandic words, foreign-language article titles. No input will fix them, and they should not steer what is built.

The copy test confirms the first point. A 128-byte passage seen before costs 0.69 bits per byte instead of 1.8, at any distance up to 6,000 bytes. The plain model only gains while the first copy is within its 512 bytes. Copying is good, but not yet near the possible 0.

## Tests of new ideas

Three ideas were measured before building anything; one found a real problem, two found too little to build on.

**Short prompts confuse the memory model.** On "The capital of France is Paris. ... The capital of France is Paris." with nothing before it, the memory model was worse than the plain one (1.13 against 1.06 bits per byte). It ignored a cache that was sure: for the "a" after the second "P" it needed 2.99 bits, against 0.16 with the cache switched off. On real text with 8,000 bytes of history the same model scored 0.77 against 1.10 and followed the cache. Cause: in training almost every window had a full document before it, so a text start is unknown territory. This also explains the odd sample texts and the weak knowledge-question scores.

**"The text is about cats, so expect animal words" helps very little.** `topic_test.py` counted which words occur together in the training text (church → anglican, deacons, communion; football → maradona, fifa, uefa). Using the text before a new word to boost its partners saved only 0.07 to 0.09 bits per new word, at most 0.003 on the overall score. The topic narrows the choice from about 14 bits to 13.9; it does not name the word. A cache of words already used saves about 4 bits per repeated word, but the byte cache already does most of that.

**Word types as input would add nothing.** The model already knows the next word's type better (39%) than a counted table over the last three word types (21%).

Why "Paris" fails as a knowledge question:

- Wikipedia writes the fact the other way round ("Paris is the capital of France"). Tables only look backwards along exact strings, and transformers are known to struggle with reversing a learned fact.
- Wikipedia links names, so the model's top guess "\[" was the right style.
- The prompt had no document before it.

## What we build next

The next training run bundles the three changes with evidence behind them; semantic memory comes with the scaling stage.

**The next run on enwik8:**

1. **Structure state as input:** a small state machine over the whole document that tracks templates, links, lists, tables and line starts. It fills the two measured gaps.
2. **Memory fed into the middle and late layers too,** each with its own gate that starts at zero. Training then begins exactly at the old model, and the learned gates show which layer wants which memory.
3. **Start-of-text training:** some windows get a short or empty history, so short prompts and generation work.

**Tests without retraining:**

- **Counting while reading:** every scored window is added to a growing count table. This saves without gradients, and compares directly with learning while reading (worth 0.04).
- **Two curriculum variants** as options for `search.py`: short contexts first, and the tables trusted less step by step.

**Grammar and meaning, trained from scratch:** the tests above only asked whether an already trained model gains from new inputs. A model trained with them from the start may organise itself differently, as it did with the tables. So grammar classes (word types) and meaning sub-classes are tested from scratch, with the memory fed into several layers so the model chooses where each input goes. A dictionary stays out (letters inside words are already cheap).

### The bigger picture: five kinds of memory

| Memory | What it holds | Example | Status |
| --- | --- | --- | --- |
| text memory | exact byte and word sequences, from training and from the article | "New York: Routledge. ISBN" | built: tables and document cache |
| structure memory | where the model is in the document | inside a template, a list, a table | next run |
| semantic memory | meaning: related concepts, synonyms, word senses | cow → milk; "the French capital" = Paris | scaling stage |
| knowledge memory | facts, usable in both directions | Paris is the capital of France | later, on web text |
| learning memory | what the model saves while reading | this article's names and style | learning while reading built; counting while reading next |

**Semantic memory, thought big.** The topic test used word pairs counted in 90 MB, the crudest possible kind of meaning. A large model holds far richer associations, the "cow → milk" that pops up in a mind. The plan is to *compile* them, not run them: take a large model's embeddings or predictions once, offline, and turn them into tables (nearest concepts per word, concept groups, sense groups). At run time only lookups happen, which keeps the idea of the project: knowledge without gradients and without a big model in the loop.

The probe says where such hints belong. The type of the next word is decided only in layers 10 to 12, so semantic hints should enter there, through the gates of change 2, not at layer 0.

**Knowledge memory** needs care on enwik8: Wikidata is newer than the 2006 enwik8 text, so using it there would be knowledge from the future. On web text, with a teacher, it is fair.

**The rule for adding anything:** measure first (the tools below), keep what is measurable. On enwik8 that means at least 0.003, the difference between two identical runs. Semantic and knowledge memory are judged on web text, where the effect of scale shows.

## The tools

Five scripts sit next to the trainer, and each answers one question in minutes, without training.

| Script | Question it answers |
| --- | --- |
| `trace.py` | What did each table and each layer think, letter by letter, for one piece of text? |
| `analyze.py` | What is each part of the memory worth, where does the gain come from, how far does each layer look? |
| `probe_layers.py` | Which facts can be read from each layer (structure, names, copying, word types)? |
| `errors.py` | Which kinds of words cost the bits, new or seen before? |
| `topic_test.py` | Would knowing the article's other words help predict new words? |

```
python trace.py --feat runs\p_e8l_cache_best.pt --alone runs\p_e8f_alone_best.pt --text_file data\enwik8.valid --offset 1000000 --length 9000 --show 300
python analyze.py --feat runs\p_e8l_cache_best.pt --alone runs\p_e8f_alone_best.pt --test_file data\enwik8.valid --out paper\analysis_e8l
python probe_layers.py --feat runs\p_e8l_cache_best.pt --alone runs\p_e8f_alone_best.pt --test_file data\enwik8.valid --pos
python errors.py --feat runs\p_e8l_cache_best.pt --alone runs\p_e8f_alone_best.pt --test_file data\enwik8.valid
python topic_test.py --train data\enwik8.train --test_file data\enwik8.valid
```

`trace.py` with a short `--text` shows the start-of-text problem; give it `--text_file` with an offset for realistic behaviour. `probe_layers.py --pos` needs `pip install nltk` once.
