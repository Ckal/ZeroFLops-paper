"""
experts.py - are these the right experts? Where is the next bit to be found?

For every byte of the validation text, per kind of byte (memory sure, first letters of
words, rest of words, spaces/punctuation/markup):

  model          bits per byte of the full model
  best expert    bits of the single best expert for that kind (one expert, fixed)
  oracle         bits if, for EVERY byte, the expert that happened to be best were
                 chosen (cheating: it looks at the answer) - the most any routing of
                 THESE experts could ever give
  in top-1/top-3 how often the right byte is the first / among the first three
                 choices of at least one expert
  per expert     bits and top-1 right for each expert alone

Reading it:
  - model far above oracle  -> the experts KNOW it, the model doesn't pick it:
                               better routing/gates/transformer would pay
  - model near/below oracle -> the experts don't know it: only new experts (or a
                               bigger transformer) can help there
  - right byte in no expert's top-3 -> new information the memory never has

  python experts.py --feat runs\\gold_best.pt
"""
import argparse, math, os, sys

import numpy as np
import torch
import torch.nn.functional as F

import analyze as A
from workspace import KINDS, KIND_TEXT, kinds_of

LN2 = math.log(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat", required=True)
    ap.add_argument("--load_hard", default="")
    ap.add_argument("--test_file", default="data/enwik8.valid")
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    tr = A.TR = A.load_trainer(os.path.join(here, "hard_residual_lm.py"))
    model, hm, info = A.load_model(tr, args.feat, args.load_hard, args.device)
    if hm is None:
        raise SystemExit("--feat must be a memory model")
    val = np.fromfile(args.test_file, dtype=np.uint8)
    val_t = torch.from_numpy(val)
    H, T = hm.hist, info["ctx"]
    q = T // 2
    starts = tr.val_starts(len(val), H, T, args.windows, "spread")
    wf_all = torch.from_numpy(tr.word_features(val, hm.cls_of)[0]) if hm.word_tabs else None
    names = None
    acc = {}                                     # kind -> dict of sums

    def add(k, key, v):
        acc.setdefault(k, {}).setdefault(key, 0.0)
        acc[k][key] += float(v)

    with torch.no_grad():
        for bi in range(0, len(starts), args.batch):
            st = starts[bi:bi + args.batch]
            buf = tr.gather(val_t, st, H + T + 1).to(args.device).long()
            x, y, fin = tr.split(buf, H)
            wf = tr.gather(wf_all, st, *hm.wf_span(T)).to(args.device) if wf_all is not None else None
            hard = hm.query(fin, wf, pad=tr.pad_of(st, args.device))
            logs = hard[0]
            names = names or list(logs.keys())
            lg = model(x, hard).float()
            kk = kinds_of(x, y, logs)[:, q:]
            yq = y[:, q:]
            mb = F.cross_entropy(lg[:, q:].reshape(-1, 256), yq.reshape(-1), reduction="none").reshape(yq.shape) / LN2
            eb = torch.stack([-logs[n][:, q:].float().gather(-1, yq[..., None]).squeeze(-1) / LN2 for n in names])
            top3 = torch.stack([logs[n][:, q:].topk(3, -1).indices for n in names])          # E, B, T, 3
            hit1 = (top3[..., 0] == yq).any(0)
            hit3 = (top3 == yq[..., None]).any(-1).any(0)
            e1 = (top3[..., 0] == yq)                                                          # E, B, T
            m1 = lg[:, q:].argmax(-1) == yq
            oracle = eb.min(0).values
            for k in range(4):
                m = kk == k
                n = int(m.sum())
                if not n:
                    continue
                add(k, "n", n)
                add(k, "model", mb[m].sum())
                add(k, "model1", m1[m].sum())
                add(k, "oracle", oracle[m].clamp(max=16).sum())
                add(k, "hit1", hit1[m].sum())
                add(k, "hit3", hit3[m].sum())
                for i, nm in enumerate(names):
                    add(k, "e:" + nm, eb[i][m].clamp(max=16).sum())
                    add(k, "e1:" + nm, e1[i][m].sum())
    tot = sum(acc[k]["n"] for k in acc)
    print(f"\n{args.feat}: {int(tot):,} bytes of {args.test_file}\n")
    print(f"{'kind':>30s} {'share':>6s} {'model':>7s} {'best expert':>20s} {'oracle':>7s} "
          f"{'model top-1':>11s} {'any expert top-1':>16s} {'top-3':>6s} {'share of loss':>13s}")
    model_total = sum(acc[k]["model"] for k in acc)
    for k in sorted(acc):
        a, n = acc[k], acc[k]["n"]
        be = min(names, key=lambda nm: a["e:" + nm])
        print(f"{KIND_TEXT[KINDS[k]]:>30s} {100 * n / tot:5.0f}% {a['model'] / n:7.3f} "
              f"{be + ' ' + format(a['e:' + be] / n, '.3f'):>20s} {a['oracle'] / n:7.3f} "
              f"{100 * a['model1'] / n:10.1f}% {100 * a['hit1'] / n:15.1f}% {100 * a['hit3'] / n:5.1f}% "
              f"{100 * a['model'] / model_total:12.0f}%")
    print(f"\nper expert alone: bits per byte (right as first choice), by kind")
    print(f"{'expert':>12s} " + " ".join(f"{KINDS[k]:>16s}" for k in sorted(acc)))
    for nm in names:
        print(f"{nm:>12s} " + " ".join(
            f"{acc[k]['e:' + nm] / acc[k]['n']:7.3f} ({100 * acc[k]['e1:' + nm] / acc[k]['n']:4.0f}%)" for k in sorted(acc)))
    print("\nReading it: where 'model' is far above 'oracle', the experts already hold the answer and the model")
    print("fails to pick it (routing). Where they are close, the experts don't know it: new experts needed.")
    print("'top-3' = the right byte is among the first three choices of at least one expert.")


if __name__ == "__main__":
    main()
