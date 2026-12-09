"""
causal.py - causal tracing for our byte model: WHERE is the answer prepared?

The method of ROME / VINDEX-style knowledge tracing (Meng et al. 2022), for our
model. Two texts of the same length that differ in one place:

  clean    "...the capital of France is Paris. ... the capital of France is P"
  corrupt  "...the capital of Spain_ is Paris. ... the capital of France is P"

The model reads both. Then, one at a time, ONE number-list (the hidden state of
one layer at one position) is copied from the clean run into the corrupt run,
and we measure how much of the clean answer comes back ("recovery"):

  100% = this layer at this position carries what makes the difference
    0% = it does not

The "mem" row copies only the memory input (the tables' and cache's answer) at
that position. If "mem" recovers a lot, the knowledge sits in the memory; if
the middle layers do, the transformer computed it.

  python causal.py --feat runs\\p_e8l_cache_best.pt ^
      --clean   "The river in Paris is the Seine. The river in Paris is the S" ^
      --corrupt "The river in Rome_ is the Tiber. The river in Paris is the S" ^
      --target eine

--target: the bytes that should follow (scored in the clean continuation).
--before_file data\\enwik8.valid --before_offset 1000000 puts real text in
front of both (the model is used to having a document before it).
"""
import argparse, math, os, sys

import numpy as np
import torch
import torch.nn.functional as F

import analyze as A

LN2 = math.log(2)


def show(b):
    c = chr(b)
    return {"\n": "|", " ": "_"}.get(c, c if 32 < b < 127 else "?")


def inputs(tr, hm, text, T, dev):
    H = hm.hist if hm is not None else 1
    b = list(text)[-(T + 1):]
    before = list(text)[:-len(b)][-H:]
    npad = H - len(before)
    lead = [32] * npad + before
    fin = torch.tensor(lead + b[:-1], device=dev)[None]
    x = fin[:, H:]
    hard = None
    if hm is not None:
        wf = None
        if hm.word_tabs:
            full, _ = tr.word_features(np.array(lead + b[:-1], dtype=np.uint8), hm.cls_of)
            wf = torch.from_numpy(full[-(fin.shape[1] if hm.wf_full else x.shape[1]):]).to(dev)[None]
        hard = hm.query(fin, wf, pad=torch.tensor([npad], device=dev))
    return x, hard


@torch.no_grad()
def score(model, x, hard, tgt_pos, tgt, patch=None):
    """log2-probability of the target bytes (each predicted at its position)."""
    hs = A.internals(model, x, hard, patch=patch)
    lg = F.log_softmax(A.final_logits(model, hs[-1], hard[0] if hard else None).float(), -1)[0]
    return float(lg[tgt_pos, tgt].sum()) / LN2, hs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat", required=True, help="the model (with or without memory)")
    ap.add_argument("--clean", required=True)
    ap.add_argument("--corrupt", required=True, help="same length as --clean, different in one place")
    ap.add_argument("--target", required=True, help="the bytes that follow the clean text")
    ap.add_argument("--before_file", default="", help="real text put in front of both")
    ap.add_argument("--before_offset", type=int, default=1_000_000)
    ap.add_argument("--before_len", type=int, default=8000)
    ap.add_argument("--show", type=int, default=0, help="positions to show (default: the whole text)")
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
    A.LN2 = LN2
    dev = args.device
    clean, corrupt = args.clean.encode("utf-8"), args.corrupt.encode("utf-8")
    if len(clean) != len(corrupt):
        raise SystemExit(f"--clean has {len(clean)} bytes, --corrupt {len(corrupt)}: make them the same length "
                         f"(pad a shorter word with _ or spaces)")
    before = b""
    if args.before_file:
        with open(args.before_file, "rb") as f:
            f.seek(args.before_offset)
            before = f.read(args.before_len) + b"\n"
    tgt_b = args.target.encode("utf-8")
    model, hm, info = A.load_model(tr, args.feat, "", dev)
    T = info["ctx"]
    n_text = len(clean)
    if n_text + len(tgt_b) > T:
        raise SystemExit(f"text + target must fit into the model's window of {T} bytes")
    # the model reads text + target[:-1]; target byte j is predicted at the position before it
    full_c = before + clean + tgt_b
    full_x = before + corrupt + tgt_b
    xc, hc = inputs(tr, hm, full_c, T, dev)
    xx, hx = inputs(tr, hm, full_x, T, dev)
    n = xc.shape[1]
    tgt = torch.tensor(list(tgt_b), device=dev)
    tgt_pos = torch.arange(n - len(tgt_b), n, device=dev)
    s_clean, hs_c = score(model, xc, hc, tgt_pos, tgt)
    s_cor, _ = score(model, xx, hx, tgt_pos, tgt)
    ev_c = A.make_extra(model, *hc) if hc is not None and model.gpt.extra is not None else None
    gap = s_clean - s_cor
    print(f"model {args.feat} ({info['params'] / 1e6:.1f}M, {info['layers']} layers)")
    print(f"target '{args.target}': clean {-s_clean:.2f} bits, corrupt {-s_cor:.2f} bits "
          f"(difference {gap:.2f} bits)")
    if gap < 0.5:
        print("the two texts lead to almost the same answer: choose a corruption that matters more")
        if gap <= 0:
            return
    start = n - len(tgt_b) - n_text + 1             # position that holds the first clean/corrupt byte
    shown = list(range(max(start, n - len(tgt_b) - (args.show or n_text)), n - len(tgt_b) + 1))
    rows = (["mem"] if ev_c is not None else []) + list(range(len(hs_c)))     # every layer pass
    grid = {}
    for r in rows:
        for p in shown:
            pos = torch.tensor([p], device=dev)
            val = ev_c[:, p] if r == "mem" else hs_c[r][:, p]
            s, _ = score(model, xx, hx, tgt_pos, tgt, patch={r: (pos, val)})
            grid[(r, p)] = (s - s_cor) / gap
    diff = {i for i in range(n_text) if clean[i] != corrupt[i]}
    print("\nrecovery when one state is copied from the clean run (in %; '##' = 80% or more)\n")
    head = "".join(show(full_c[len(before) + (p - start)]) if 0 <= p - start < len(full_c) - len(before) else " "
                   for p in shown)
    mark = "".join("^" if (p - start) in diff else " " for p in shown)
    print("          " + "".join(f"{c:>3s}" for c in head))
    print("          " + "".join(f"{c:>3s}" for c in mark))
    for r in rows:
        line = ""
        for p in shown:
            v = grid[(r, p)]
            line += "  #" if v >= 0.8 else f"{int(round(100 * max(-9, min(v, 0.99)))):3d}" if v >= 0.05 else "  ."
        print(f"{('memory' if r == 'mem' else 'layer ' + str(r)):>9s} {line}")
    best = sorted(grid.items(), key=lambda kv: -kv[1])[:6]
    print("\nstrongest single states:")
    for (r, p), v in best:
        c = show(full_c[len(before) + (p - start)]) if 0 <= p - start < len(clean) + len(tgt_b) else "?"
        print(f"  {('memory' if r == 'mem' else 'layer ' + str(r)):>9s} at '{c}' (position {p - start}): {v:.0%}")
    print("\nReading it: the column under the changed letters (^) shows where the difference enters; follow")
    print("the high numbers to the right and down to see which layer carries it to the answer.")


if __name__ == "__main__":
    main()
