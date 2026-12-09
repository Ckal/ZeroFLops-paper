"""
topic_test.py - would "the text is about cats, so expect animal words" help?

A quick test before building anything. It works on whole words, not bytes:

  1. From the training text it counts which words occur together in the same
     stretch of text (2,048 bytes) more often than chance: "cat" -> "kitten",
     "fur", "pet", "mouse" (positive PMI, the 50 strongest partners per word).
  2. On the test text, at every content word (not "the", "of", ...), it guesses
     the word three ways and measures the bits:
       frequency only      how common the word is in general
       + related words     boosted if its partners occurred in the text before
       + word cache        boosted if the word itself occurred before
  3. It does this twice: with all the text before (8,192 bytes), and with only
     the text the transformer can NOT see (8,192 to 512 bytes back). The second
     number is what a new input could add that the model cannot work out itself.

The boost strengths are fitted on the first half of the words and the bits
are measured on the second half, so the gain is not flattered.

  python topic_test.py --train data\\enwik8.train --test_file data\\enwik8.valid

Takes a few minutes (the word counting on the GPU is the main cost).
"""
import argparse, collections, math, re, sys, time

import numpy as np
import torch

WORD = re.compile(rb"[a-z\x80-\xff]+")
LN2 = math.log(2)


def words_of(text):
    """Lowercased words and their byte offsets."""
    low = text.lower()
    ws, offs = [], []
    for m in WORD.finditer(low):
        ws.append(m.group())
        offs.append(m.start())
    return ws, np.array(offs, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test_file", required=True)
    ap.add_argument("--max_train_bytes", type=int, default=0)
    ap.add_argument("--max_test_bytes", type=int, default=3_000_000)
    ap.add_argument("--vocab", type=int, default=20000, help="words with related-word lists")
    ap.add_argument("--stop", type=int, default=150, help="most frequent words count as function words")
    ap.add_argument("--seg", type=int, default=2048, help="bytes per stretch for counting word pairs")
    ap.add_argument("--k", type=int, default=50, help="partners kept per word")
    ap.add_argument("--look", type=int, default=8192)
    ap.add_argument("--near", type=int, default=512, help="the transformer's window")
    ap.add_argument("--eval_words", type=int, default=8000, help="content words scored (spread over the text)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    dev = args.device
    t0 = time.time()
    with open(args.train, "rb") as f:
        tr_text = f.read(args.max_train_bytes or -1)
    tw, toff = words_of(tr_text)
    cnt = collections.Counter(tw)
    vocab = [w for w, _ in cnt.most_common(args.vocab)]
    V = len(vocab)
    wid = {w: i for i, w in enumerate(vocab)}
    print(f"training text: {len(tr_text):,} bytes, {len(tw):,} words, vocab {V:,} ({time.time() - t0:.0f}s)")
    ids = np.array([wid.get(w, -1) for w in tw], dtype=np.int64)
    keep = ids >= 0
    seg = toff[keep] // args.seg
    ids_k = ids[keep]
    n_seg = int(seg.max()) + 1
    # binary segment x word matrix, multiplied with itself in chunks of segments
    C = torch.zeros(V, V, device=dev, dtype=torch.float32)
    df = torch.zeros(V, device=dev, dtype=torch.float32)
    pairs = np.unique(seg * V + ids_k)
    ps, pw = pairs // V, pairs % V
    step = 4096
    for lo in range(0, n_seg, step):
        m = (ps >= lo) & (ps < lo + step)
        D = torch.zeros(step, V, device=dev, dtype=torch.float16 if dev.startswith("cuda") else torch.float32)
        D[torch.from_numpy(ps[m] - lo).to(dev), torch.from_numpy(pw[m]).to(dev)] = 1
        C += (D.t() @ D).float()
        df += D.float().sum(0)
        del D
    N = float(n_seg)
    pmi = torch.log((C * N + 1e-9) / (df[:, None] * df[None, :] + 1e-9))
    pmi[C < 3] = 0
    pmi.clamp_(min=0)
    pmi.fill_diagonal_(0)
    pmi[:args.stop, :] = 0                     # function words trigger nothing
    pmi[:, :args.stop] = 0                     # ... and are not predicted by triggers
    topv, topi = pmi.topk(args.k, dim=1)
    topv, topi = topv.cpu().numpy().astype(np.float32), topi.cpu().numpy()
    del C, pmi
    uni = np.array([cnt[w] for w in vocab], dtype=np.float64)
    log_uni = np.log(uni / uni.sum()).astype(np.float32)
    print(f"word pairs counted over {n_seg:,} stretches of {args.seg} bytes ({time.time() - t0:.0f}s)")
    w0 = vocab[args.stop + 200] if V > args.stop + 200 else vocab[-1]
    for probe_w in [b"cat", b"football", b"church", w0]:
        if probe_w in wid:
            i = wid[probe_w]
            print(f"   {probe_w.decode('utf-8', 'replace'):10s} -> " +
                  ", ".join(vocab[j].decode("utf-8", "replace") for j, x in zip(topi[i][:10], topv[i][:10]) if x > 0))

    with open(args.test_file, "rb") as f:
        te_text = f.read(args.max_test_bytes or -1)
    sw, soff = words_of(te_text)
    sid = np.array([wid.get(w, -1) for w in sw], dtype=np.int64)
    n = len(sw)
    print(f"test text: {len(te_text):,} bytes, {n:,} words")

    targets = np.array([i for i in range(n) if sid[i] >= args.stop])
    every = max(1, len(targets) // args.eval_words)
    evals = set(targets[::every].tolist())
    AL = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=np.float32)
    GA = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    A_, G_ = [g.ravel() for g in np.meshgrid(AL, GA, indexing="ij")]      # 30 combinations
    content = np.arange(V) >= args.stop
    print(f"{len(targets):,} content words in vocab, {len(evals):,} of them scored\n")
    print("bits per content word (lower is better; boosts fitted on half the words, scored on the other half)\n")
    print("history used / which words".ljust(52) + "words".rjust(7) + "freq only".rjust(11) +
          "+ related".rjust(11) + "+ cache".rjust(9) + "+ both".rjust(9))
    for name, near in (("all text before (8,192 bytes)", 0),
                       ("only beyond the transformer's 512", args.near)):
        score = np.zeros(V, dtype=np.float32)      # sum of PMI from distinct history words
        hcnt = np.zeros(V, dtype=np.int32)          # history occurrences per word
        lo = hi = 0                                  # history = words [lo, hi)
        nh = 0                                       # distinct content words in the history
        res = []                                     # (seen before?, bits for each combination)
        for i in targets.tolist():
            a = soff[i]
            while hi < i and soff[hi] < a - near:
                v = sid[hi]
                if v >= 0:
                    if hcnt[v] == 0 and v >= args.stop:
                        score[topi[v]] += topv[v]
                        nh += 1
                    hcnt[v] += 1
                hi += 1
            while lo < hi and soff[lo] < a - args.look:
                v = sid[lo]
                if v >= 0:
                    hcnt[v] -= 1
                    if hcnt[v] == 0 and v >= args.stop:
                        score[topi[v]] -= topv[v]
                        nh -= 1
                lo += 1
            if i not in evals:
                continue
            v = sid[i]
            cache = ((hcnt > 0) & content).astype(np.float32)
            rel = score / max(1, nh) * 10              # mean PMI from the history's words (x10)
            lg = log_uni[None, :] + A_[:, None] * rel[None, :] + G_[:, None] * cache[None, :]
            m = lg.max(1, keepdims=True)
            logz = m[:, 0] + np.log(np.exp(lg - m).sum(1))
            res.append((bool(hcnt[v] > 0), (logz - lg[:, v]) / LN2))
        for label, want in (("new words (not in history)", False), ("words seen in history", True)):
            B = np.array([b for sn, b in res if sn == want])
            if len(B) < 40:
                continue
            fit, test = B[0::2].mean(0), B[1::2].mean(0)

            def best(mask):
                k = np.flatnonzero(mask)
                return test[k[np.argmin(fit[k])]]
            f0 = test[np.flatnonzero((A_ == 0) & (G_ == 0))[0]]
            f1 = best(G_ == 0)
            f2 = best(A_ == 0)
            f3 = best(np.ones_like(A_, dtype=bool))
            print(f"{name}, {label}".ljust(52) + f"{len(B):7,d}{f0:11.2f}{f1:11.2f}{f2:9.2f}{f3:9.2f}")
    print("\nRead it as: bits per content word saved by knowing the text's other words. For the decision,")
    print("look at 'beyond the transformer's window': only that part is something the model cannot see now.")
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()