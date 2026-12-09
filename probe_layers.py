"""
probe_layers.py - what is written on the model's "notepad" after each layer?

Every layer of the transformer adds to a list of 512 numbers per position (the
hidden state). Only the last layer turns it into a guess for the next byte; the
middle layers write things the later layers need. This script asks, layer by
layer: can a simple linear read-out (one small classifier, trained here) find a
given fact in those numbers? If yes, the model "knows" it at that layer.

The facts are computed from the text by plain rules, with the full document
before the window (so they can depend on things far outside the 512-byte window):

  in [[link]]      inside a [[...]] link
  in {{template}}  inside a {{...}} template
  line kind        what the current line starts with: * list, = heading,
                   | or { table, : or # indent, else normal text (5 kinds)
  next kind        what the next byte will be: lowercase, uppercase, digit,
                   space, newline, other (6 kinds)
  word starts next the next byte begins a new word
  copy would work  the last 8 bytes occurred earlier (within 8,192 bytes) and
                   the byte after that earlier occurrence IS the next byte
  inside a Name    the current word started with a capital letter

Reading the table: "known" = how much better than always guessing the most
common answer (0% = nothing found, 100% = always right). Compare where along
the layers a fact appears, and memory model against plain model. A fact the
model never gets to a high level is information it lacks: a candidate for a
new input. A fact it already has at layer 1-2 is not worth an extra input.

  python probe_layers.py --feat runs\\p_e8l_cache_best.pt --alone runs\\p_e8f_alone_best.pt ^
      --test_file data\\enwik8.valid
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

import analyze as A

LABELS = [("in [[link]]", 2), ("in {{template}}", 2), ("line kind", 5), ("next kind", 6),
          ("word starts next", 2), ("copy would work", 2), ("inside a Name", 2)]


def byte_labels(v, look=8192, k=8):
    """One row of labels per byte position i (the byte just read is v[i])."""
    n = len(v)
    out = np.zeros((n, len(LABELS)), dtype=np.int8)
    low = (v >= 97) & (v <= 122)
    up = (v >= 65) & (v <= 90)
    let = low | up | (v >= 128)
    nxt = np.empty(n, dtype=np.int8)
    nx = np.append(v[1:], 32)
    nxt[:] = 5
    nxt[(nx >= 97) & (nx <= 122)] = 0
    nxt[(nx >= 65) & (nx <= 90)] = 1
    nxt[(nx >= 48) & (nx <= 57)] = 2
    nxt[nx == 32] = 3
    nxt[nx == 10] = 4
    out[:, 3] = nxt
    nlet = np.append(let[1:], False)
    out[:, 4] = (nlet & ~let).astype(np.int8)
    link = tpl = 0
    line = 4
    name = 0
    pos = {}
    h = 0
    mask = (1 << 64) - 1
    vb = v.tobytes()
    t0 = time.time()
    for i in range(n):
        c = vb[i]
        p = vb[i - 1] if i else 0
        if c == 91 and p == 91:
            link += 1
        elif c == 93 and p == 93:
            link = max(0, link - 1)
        elif c == 123 and p == 123:
            tpl += 1
        elif c == 125 and p == 125:
            tpl = max(0, tpl - 1)
        if c == 10:
            link, line = 0, 4
        elif p == 10:
            line = {42: 0, 61: 1, 124: 2, 123: 2, 58: 3, 35: 3}.get(c, 4)
        if let[i] and not (i and let[i - 1]):
            name = 1 if up[i] else 0
        elif not let[i]:
            name = 0
        out[i, 0] = link > 0
        out[i, 1] = tpl > 0
        out[i, 2] = line
        out[i, 6] = name
        if i >= k - 1:
            key = vb[i - k + 1:i + 1]
            j = pos.get(key)
            out[i, 5] = j is not None and i - j <= look and i + 1 < n and vb[j + 1] == vb[i + 1]
            pos[key] = i
    print(f"labels for {n:,} bytes ({time.time() - t0:.0f}s)")
    return out


POS_GROUPS = ["noun", "name", "verb", "adjective", "adverb", "small word", "number"]


def pos_labels(v, max_bytes=0):
    """Word type of the current word and of the next word, per byte, from the
    NLTK part-of-speech tagger (pip install nltk). -1 = no label at this byte.
    'next word type' is only set where the next byte begins a word."""
    import re
    try:
        import nltk
        try:
            nltk.pos_tag(["test"])
        except LookupError:
            for res in ("averaged_perceptron_tagger_eng", "averaged_perceptron_tagger"):
                try:
                    nltk.download(res, quiet=True)
                except Exception:
                    pass
            nltk.pos_tag(["test"])
    except Exception as e:
        raise SystemExit(f"--pos needs NLTK and its tagger: pip install nltk  ({type(e).__name__}: {e})")

    def group(t):
        if t in ("NNP", "NNPS"):
            return 1
        if t.startswith("NN"):
            return 0
        if t.startswith("VB") or t == "MD":
            return 2
        if t.startswith("JJ"):
            return 3
        if t.startswith("RB"):
            return 4
        if t == "CD":
            return 6
        return 5
    n = len(v) if not max_bytes else min(len(v), max_bytes)
    text = v[:n].tobytes().decode("latin-1")
    cur = np.full(n, -1, dtype=np.int16)
    nxt = np.full(n, -1, dtype=np.int16)
    t0 = time.time()
    tok = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d+")
    pos = 0
    seq = []                                             # word types in reading order
    for line in text.split("\n"):
        ms = list(tok.finditer(line))
        if ms:
            tags = nltk.pos_tag([m.group() for m in ms])
            for m, (_, t) in zip(ms, tags):
                g = group(t)
                seq.append(g)
                a, e = pos + m.start(), pos + m.end()
                cur[a:e] = g
                if a > 0:
                    nxt[a - 1] = g                       # the byte before the word: "a word of type g starts next"
        pos += len(line) + 1
    last = -1                                            # between words: type of the word just read
    for i in range(n):
        if cur[i] >= 0:
            last = cur[i]
        else:
            cur[i] = last
    print(f"word types for {n:,} bytes ({time.time() - t0:.0f}s)")
    grammar_ceiling(seq)
    return cur, nxt


def grammar_ceiling(seq):
    """How well the type of the next word follows from the types of the last
    1, 2 or 3 words alone (counted on the first half of the text, tested on the
    second half). A reference for 'next word type': if a simple counted table
    knows more than the model, that table is worth adding as an input."""
    import collections
    seq = np.asarray(seq)
    half = len(seq) // 2
    k = len(POS_GROUPS)
    base_cls = np.bincount(seq[:half], minlength=k).argmax()
    test = seq[half:]
    base = float((test[3:] == base_cls).mean())
    print("word type of the next word, from a counted table over the types of the last words:")
    for order in (1, 2, 3):
        cnt = collections.defaultdict(lambda: np.zeros(k, dtype=np.int64))
        for i in range(order, half):
            cnt[tuple(seq[i - order:i])][seq[i]] += 1
        hits = [cnt[tuple(test[i - order:i])].argmax() == test[i] if tuple(test[i - order:i]) in cnt
                else base_cls == test[i] for i in range(3, len(test))]
        acc = float(np.mean(hits))
        print(f"   last {order} word type{'s' if order > 1 else ' '}: known {(acc - base) / (1 - base):4.0%}"
              f"   (right {acc:.0%}, always-guess {base:.0%})")


def fit_probe(X, y, n_cls, tr_idx, te_idx, dev, steps=300):
    """Linear read-out with softmax; returns accuracy on held-out windows."""
    tr_idx, te_idx = tr_idx[y[tr_idx] >= 0], te_idx[y[te_idx] >= 0]      # -1 = no label here
    Xt, yt = X[tr_idx].to(dev).float(), y[tr_idx].to(dev).long()
    Xe, ye = X[te_idx].to(dev).float(), y[te_idx].to(dev).long()
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-4
    Xt, Xe = (Xt - mu) / sd, (Xe - mu) / sd
    W = torch.zeros(Xt.shape[1], n_cls, device=dev, requires_grad=True)
    b = torch.zeros(n_cls, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.01, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(Xt @ W + b, yt).backward()
        opt.step()
    with torch.no_grad():
        return float(((Xe @ W + b).argmax(-1) == ye).float().mean())


@torch.no_grad()
def collect(model, tr, hm, val_t, wf_val, starts, H, T, sel, dev, batch, with_mem):
    """Hidden states after every layer at the positions sel, for all windows."""
    rows = []
    for bi in range(0, len(starts), batch):
        st = starts[bi:bi + batch]
        buf = tr.gather(val_t, st, H + T + 1).to(dev).long()
        x, y, fin = tr.split(buf, H)
        hard = None
        if with_mem:
            wf = tr.gather(wf_val, st, *hm.wf_span(T)).to(dev) if wf_val is not None else None
            hard = hm.query(fin, wf, pad=tr.pad_of(st, dev))
        hs = A.internals(model, x, hard)
        rows.append(torch.stack([h[:, sel, :] for h in hs], 0).half().cpu())   # (L+1, B, S, d)
    return torch.cat(rows, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat", required=True, help="*_best.pt of a model trained with the memory")
    ap.add_argument("--alone", default="", help="*_best.pt of a plain model (same ctx)")
    ap.add_argument("--test_file", required=True, help="text to read, e.g. data\\enwik8.valid")
    ap.add_argument("--windows", type=int, default=256)
    ap.add_argument("--per_window", type=int, default=64, help="positions per window (from its second half)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="", help="json file (default: probe_layers.json next to --feat)")
    ap.add_argument("--pos", action="store_true",
                    help="also probe word types (noun, verb, ...) of the current and the next word (needs nltk)")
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
    torch.manual_seed(0)

    models = {}
    m, hm, info = A.load_model(tr, args.feat, "", dev)
    if hm is None:
        raise SystemExit("--feat must be a model trained with the memory")
    models["memory"] = (m, info)
    if args.alone:
        m2, h2, i2 = A.load_model(tr, args.alone, "", dev)
        if h2 is not None or i2["ctx"] != info["ctx"]:
            raise SystemExit("--alone must be a plain model with the same ctx")
        models["plain"] = (m2, i2)
    T = info["ctx"]
    val = np.fromfile(args.test_file, dtype=np.uint8)
    lab = byte_labels(val).astype(np.int16)
    labels = list(LABELS)
    if args.pos:
        cur, nxt = pos_labels(val)
        lab = np.concatenate([lab, cur[:, None], nxt[:, None]], 1)
        labels += [("word type now", len(POS_GROUPS)), ("next word type", len(POS_GROUPS))]
    H = hm.hist
    starts = tr.val_starts(len(val), H, T, args.windows, "spread")
    starts = [s for s in starts if s >= 0] or starts           # full history before every window
    rng = np.random.default_rng(0)
    sel = torch.from_numpy(np.sort(rng.choice(np.arange(T // 2, T), min(args.per_window, T - T // 2), replace=False)))
    gidx = (np.asarray(starts)[:, None] + H + sel.numpy()[None, :])   # index of the byte just read
    Y = torch.from_numpy(lab[gidx.ravel()].astype(np.int64))
    nW = len(starts)
    win = np.repeat(np.arange(nW), len(sel))
    tr_idx = torch.from_numpy(np.flatnonzero(win % 4 != 0))
    te_idx = torch.from_numpy(np.flatnonzero(win % 4 == 0))
    val_t = torch.from_numpy(val)
    wf_val = torch.from_numpy(tr.word_features(val, hm.cls_of)[0]) if hm.word_tabs else None
    print(f"{nW} windows x {len(sel)} positions = {len(Y):,} samples "
          f"({len(tr_idx):,} to fit, {len(te_idx):,} to test)\n")

    res = {}
    for name, (model, inf) in models.items():
        t0 = time.time()
        Hs = collect(model, tr, hm, val_t, wf_val, starts, H,
                     T, sel.to(dev), dev, args.batch, name == "memory")
        L1 = Hs.shape[0]
        Hs = Hs.reshape(L1, -1, Hs.shape[-1])
        res[name] = {}
        for j, (lname, ncls) in enumerate(labels):
            y = Y[:, j]
            yt_, ye_ = y[tr_idx][y[tr_idx] >= 0], y[te_idx][y[te_idx] >= 0]
            base = float((ye_ == torch.bincount(yt_, minlength=ncls).argmax()).float().mean())
            accs = [fit_probe(Hs[l], y, ncls, tr_idx, te_idx, dev) for l in range(L1)]
            res[name][lname] = dict(base=base, acc=accs,
                                    known=[(a - base) / max(1e-9, 1 - base) for a in accs])
        print(f"{name}: {L1 - 1} layers probed ({time.time() - t0:.0f}s)")

    L1 = len(next(iter(res["memory"].values()))["acc"])
    show = sorted({l for l in (0, 1, 2, 3) if l < L1} | set(range(4, L1, max(1, (L1 - 1) // 4))) | {L1 - 1})
    print("\nHow well each fact can be read from the hidden state after each layer")
    print("(known: 0% = no better than always guessing the most common answer, 100% = always right)\n")
    head = "fact".ljust(18) + "model ".ljust(8) + "always-guess ".rjust(13) + "".join(
        f"L{l}".rjust(7) for l in show)
    print(head)
    print("-" * len(head))
    for lname, _ in labels:
        for name in res:
            r = res[name][lname]
            print((lname if name == "memory" else "").ljust(18) + name.ljust(8) +
                  f"{r['base']:.0%}".rjust(13) + "".join(f"{r['known'][l]:7.0%}" for l in show))
        print()
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.feat)), "probe_layers.json")
    with open(out, "w") as f:
        json.dump(dict(layers=show, results=res), f, indent=1)
    print(f"all numbers -> {out}")


if __name__ == "__main__":
    main()