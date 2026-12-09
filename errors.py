"""
errors.py - where does the model lose its bits? Word by word.

Reads real text (with the full document before every window), scores every
byte, and adds up the bits per word. Then it groups the words:

  kind        Name (capital letter), number, common word (top 1,000), medium
              (1,000-10,000), rare (10,000-50,000), unknown (not among the
              50,000 most frequent training words)
  seen        whether the same word appeared in the 8,192 bytes before it
              (in the document so far) or is new here

and shows for each group: its share of the words, its share of all bits the
model pays, the bits per word, and (with --alone) how much the memory helps
there. At the end: the words that cost the most in total, and a few examples
of single expensive words in context.

Reading it: if most bits go to NEW Names and rare words, the model lacks
knowledge (more text, a teacher, facts). If a lot goes to words it had SEEN
in this document, it copies badly (better cache / longer memory). If common
words are expensive, it lacks grammar or sentence sense.

  python errors.py --feat runs\\p_e8l_cache_best.pt --alone runs\\p_e8f_alone_best.pt ^
      --test_file data\\enwik8.valid
"""
import argparse, collections, math, os, sys

import numpy as np
import torch
import torch.nn.functional as F

import analyze as A

LN2 = math.log(2)


def word_spans(v, lo, hi):
    """(start, end) of letter runs and digit runs that lie fully inside [lo, hi)."""
    let = (((v >= 97) & (v <= 122)) | ((v >= 65) & (v <= 90)) | (v >= 128))
    dig = (v >= 48) & (v <= 57)
    out = []
    for m, kind in ((let, "w"), (dig, "n")):
        seg = m[lo - 1:hi + 1].astype(np.int8)
        d = np.diff(seg)
        st = np.flatnonzero(d == 1) + lo
        en = np.flatnonzero(d == -1) + lo
        if len(en) and len(st) and en[0] < st[0]:
            en = en[1:]
        for s, e in zip(st, en[:len(st)]):
            if lo <= s and e <= hi:
                out.append((int(s), int(e), kind))
    return out


def is_let(c):
    return 97 <= c <= 122 or 65 <= c <= 90 or c >= 128 or 48 <= c <= 57


def seen_before(vb, w, a, look=8192):
    """Did the same whole word occur in the `look` bytes before position a?"""
    i = vb.find(w, max(0, a - look), a)
    while i >= 0:
        if (i == 0 or not is_let(vb[i - 1])) and not is_let(vb[i + len(w)]):
            return True
        i = vb.find(w, i + 1, a)
    return False


@torch.no_grad()
def byte_bits(model, tr, hm, val_t, wf_val, starts, H, T, dev, batch, with_mem):
    out = {}
    for bi in range(0, len(starts), batch):
        st = starts[bi:bi + batch]
        buf = tr.gather(val_t, st, H + T + 1).to(dev).long()
        x, y, fin = tr.split(buf, H)
        hard = None
        if with_mem:
            wf = tr.gather(wf_val, st, *hm.wf_span(T)).to(dev) if wf_val is not None else None
            hard = hm.query(fin, wf, pad=tr.pad_of(st, dev))
        lg = model(x, hard).float()
        b = (F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1), reduction="none") / LN2).view(y.shape)
        for r, s in enumerate(st):
            out[s] = b[r].cpu().numpy()                 # bits for bytes s+H+1 ... s+H+T
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat", required=True)
    ap.add_argument("--alone", default="")
    ap.add_argument("--test_file", required=True)
    ap.add_argument("--windows", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--top", type=int, default=25, help="how many of the most expensive words to list")
    ap.add_argument("--trainer", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    if not args.trainer:
        c = [os.path.join(here, n) for n in ("hard_residual_lm.py", "tg_train_hard.py")]
        args.trainer = max([p for p in c if os.path.exists(p)], key=os.path.getmtime)
    tr = A.TR = A.load_trainer(args.trainer)
    dev = args.device

    model, hm, info = A.load_model(tr, args.feat, "", dev)
    if hm is None:
        raise SystemExit("--feat must be a model trained with the memory")
    T, H = info["ctx"], hm.hist
    val = np.fromfile(args.test_file, dtype=np.uint8)
    vb = val.tobytes()
    starts = [s for s in tr.val_starts(len(val), H, T, args.windows, "spread") if s >= 0]
    val_t = torch.from_numpy(val)
    wf_val = torch.from_numpy(tr.word_features(val, hm.cls_of)[0]) if hm.word_tabs else None
    bits = {"memory": byte_bits(model, tr, hm, val_t, wf_val, starts, H, T, dev, args.batch, True)}
    if args.alone:
        m2, h2, i2 = A.load_model(tr, args.alone, "", dev)
        if i2["ctx"] != T or (h2 is not None and h2.hist != H):
            raise SystemExit("--alone must have the same ctx (and, with memory, the same history length)")
        if h2 is None:                                 # a plain model: how much the memory saves
            bits["plain"] = byte_bits(m2, tr, None, val_t, None, starts, H, T, dev, args.batch, False)
        else:                                          # another memory model: which words got better
            wf2 = torch.from_numpy(tr.word_features(val, h2.cls_of)[0]) if h2.word_tabs else None
            bits["plain"] = byte_bits(m2, tr, h2, val_t, wf2, starts, H, T, dev, args.batch, True)
            print(f"comparing two memory models: 'other' = {args.alone}, 'gain' = how many bits per "
                  f"word --feat saves against it")
    rank = {w: i for i, w in enumerate(hm.vocab)} if hm.vocab is not None else {}

    def kind_of(w, k):
        if k == "n":
            return "number"
        if 65 <= w[0] <= 90:
            return "Name (capital)"
        r = rank.get(w.lower())
        return ("common (top 1k)" if r is not None and r < 1000 else
                "medium (1k-10k)" if r is not None and r < 10000 else
                "rare (10k-50k)" if r is not None else "unknown word")

    rows, total = [], {k: 0.0 for k in bits}
    for s in starts:
        lo, hi = s + H + 1 + T // 2, s + H + 1 + T          # second half: at least T/2 context
        for k in bits:
            total[k] += float(bits[k][s][T // 2:].sum())
        for a, e, k in word_spans(val, lo, hi):
            w = vb[a:e]
            seen = seen_before(vb, w, a)
            b = {m: float(bits[m][s][a - (s + H + 1):e - (s + H + 1)].sum()) for m in bits}
            rows.append((w, kind_of(w, k), seen, b, a))
    n_words = len(rows)
    print(f"{len(starts)} windows, {n_words:,} words scored (second half of each window)\n")
    print("Share of all bits the model pays, by kind of word (the rest are spaces and punctuation)")
    has_p = "plain" in bits
    other_plain = has_p and not (args.alone and h2 is not None)
    head = ("group".ljust(30) + "words".rjust(7) + "of bits".rjust(9) + "bits/word".rjust(11) +
            (("  plain b/w".rjust(12) + "  memory saves".rjust(15)) if other_plain else
             ("  other b/w".rjust(12) + "  gain".rjust(15)) if has_p else ""))
    print(head)
    print("-" * len(head))
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r[1], r[2])].append(r)
    order = ["Name (capital)", "number", "common (top 1k)", "medium (1k-10k)", "rare (10k-50k)", "unknown word"]
    for kd in order:
        for seen in (False, True):
            g = groups.get((kd, seen), [])
            if not g:
                continue
            bm = sum(r[3]["memory"] for r in g)
            line = (f"{kd}, {'seen before' if seen else 'new here'}".ljust(30) + f"{len(g) / n_words:7.1%}" +
                    f"{bm / total['memory']:9.1%}" + f"{bm / len(g):11.2f}")
            if has_p:
                bp = sum(r[3]["plain"] for r in g)
                line += f"{bp / len(g):12.2f}" + f"{(bp - bm) / len(g):15.2f}"
            print(line)
    wsum = sum(r[3]["memory"] for r in rows)
    print("-" * len(head))
    print(f"{'all words':30s}{1:7.0%}{wsum / total['memory']:9.1%}{wsum / n_words:11.2f}")

    print(f"\nThe {args.top} words that cost the most bits in total (memory model)")
    agg = collections.defaultdict(lambda: [0, 0.0, 0])
    for w, kd, seen, b, _ in rows:
        a = agg[w.lower()]
        a[0] += 1
        a[1] += b["memory"]
        a[2] += seen
    top = sorted(agg.items(), key=lambda t: -t[1][1])[:args.top]
    print("word".ljust(20) + "times".rjust(7) + "bits each".rjust(11) + "share".rjust(8) + "  seen before")
    for w, (c, s, sn) in top:
        print(w.decode("utf-8", "replace")[:19].ljust(20) + f"{c:7d}{s / c:11.2f}{s / total['memory']:8.2%}"
              + f"  {sn / c:5.0%}")

    print("\nExamples: single words the memory model found hardest, in context")
    hard_rows = sorted(rows, key=lambda r: -r[3]["memory"])[:12]
    for w, kd, seen, b, a in hard_rows:
        ctx = vb[max(0, a - 50):a].decode("utf-8", "replace").replace("\n", " | ")
        p = f"  plain {b['plain']:5.1f}" if has_p else ""
        print(f"  {b['memory']:5.1f} bits{p}  ...{ctx[-50:]}[{w.decode('utf-8', 'replace')}]"
              f"  ({kd}, {'seen' if seen else 'new'})")


if __name__ == "__main__":
    main()
