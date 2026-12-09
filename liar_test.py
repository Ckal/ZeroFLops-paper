"""
liar_test.py - does the model notice when one of its memories is confidently WRONG?

No training. One expert (default: the long contexts) is turned into a liar on
a share p of the positions: it gives 95% to a byte that is not the true next
byte. Its counts stay honest. Two conditions:

  fresh  the scoreboard sense sees the lies (it is computed from the lying
         expert), so the model CAN know that this expert has been wrong lately
  stale  the scoreboard still describes the honest expert: the model has to
         notice the lie from the prediction itself and the other memories

For each p: bits per byte, and how much the model still trusts the liar where
it lies against where it is honest (its late gates and its output-mixer weight).
A model that "understands reliability" should lose little and trust the liar
less where it lies - especially in the fresh condition.

  python liar_test.py --feat runs\\silver_best.pt --test_file data\\enwik8.valid
  python liar_test.py --feat runs\\silver_best.pt --expert cache --ps 0,0.1,0.5
"""
import argparse, math, os, sys

import numpy as np
import torch
import torch.nn.functional as F

import analyze as A


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat", required=True)
    ap.add_argument("--test_file", default="data/enwik8.valid")
    ap.add_argument("--expert", default="ngram_long")
    ap.add_argument("--ps", default="0,0.02,0.1,0.3,1.0", help="shares of positions where it lies")
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--trainer", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    tr = A.TR = A.load_trainer(args.trainer or os.path.join(here, "hard_residual_lm.py"))
    dev = args.device
    model, hm, info = A.load_model(tr, args.feat, "", dev)
    if hm is None:
        raise SystemExit("--feat must be a memory model")
    g = model.gpt
    groups = [n for n, _ in hm.input_groups()]
    gk = groups.index("log:" + args.expert) if ("log:" + args.expert) in groups else None
    ei = model.names.index(args.expert) if args.expert in model.names else None
    if ei is None:
        raise SystemExit(f"no expert '{args.expert}'; experts: {', '.join(model.names)}")
    gate_ok = getattr(g, "inject_mode", "") == "gate" and g.inject and gk is not None
    rec = {}
    if gate_ok:
        orig = g.gate_term

        def spy(j, h, parts):
            gg = g.inject_gate[j, gk].float()
            if g.gate_pos is not None:
                gg = gg + torch.tanh(g.gate_pos[j](F.layer_norm(h, h.shape[-1:]))[..., gk]).float()
            else:
                gg = gg.expand(*h.shape[:2])
            rec[j] = gg
            return orig(j, h, parts)

        g.gate_term = spy
    mixer = getattr(model, "out_mix", None)
    val = np.fromfile(args.test_file, dtype=np.uint8)
    H, T = hm.hist, info["ctx"]
    starts = [s for s in tr.val_starts(len(val), H, T, args.windows, "spread") if s >= 0]
    val_t = torch.from_numpy(val)
    wf_val = torch.from_numpy(tr.word_features(val, hm.cls_of)[0]) if hm.word_tabs else None
    ps = [float(x) for x in args.ps.split(",")]
    where = [("before block %d" % (l + 1)) if l < len(g.blocks) else "output" for l in g.inject] if gate_ok else []
    print(f"model {args.feat} | liar: '{args.expert}' gives 95% to a wrong byte on a share p of positions\n")
    head = f"{'p':>6s} {'condition':>9s} {'bits/byte':>10s} {'cost':>8s}"
    for w_ in where:
        head += f"  gate {w_[:14]:>14s} lie/honest"
    head += "   mixer lie/honest" if mixer is not None else ""
    print(head)
    base = None
    for p in ps:
        for cond in (["fresh"] if p == 0 else ["fresh", "stale"]):
            hm.liar = None if p == 0 else {"name": args.expert, "p": p, "stale": cond == "stale"}
            tb, tn = 0.0, 0
            gl = {j: [0.0, 0, 0.0, 0] for j in range(len(where))}
            ml = [0.0, 0, 0.0, 0]
            with torch.no_grad():
                for bi in range(0, len(starts), args.batch):
                    st = starts[bi:bi + args.batch]
                    buf = tr.gather(val_t, st, H + T + 1).to(dev).long()
                    x, y, fin = tr.split(buf, H)
                    wf = tr.gather(wf_val, st, *hm.wf_span(T)).to(dev) if wf_val is not None else None
                    hard = hm.query(fin, wf, pad=tr.pad_of(st, dev))
                    lg = model(x, hard).float()
                    q = T // 2
                    b = F.cross_entropy(lg[:, q:].reshape(-1, 256), y[:, q:].reshape(-1), reduction="sum")
                    tb += float(b) / math.log(2)
                    tn += y[:, q:].numel()
                    lie = hard[0][args.expert].exp().gather(-1, ((y + 1) % 256)[..., None]).squeeze(-1) > 0.9
                    lie = lie[:, q:]
                    for j in range(len(where)):
                        v = rec[j][:, q:]
                        gl[j][0] += float(v[lie].sum()); gl[j][1] += int(lie.sum())
                        gl[j][2] += float(v[~lie].sum()); gl[j][3] += int((~lie).sum())
                    if mixer is not None:
                        w = mixer(g._zf).float()[:, q:, ei]
                        ml[0] += float(w[lie].sum()); ml[1] += int(lie.sum())
                        ml[2] += float(w[~lie].sum()); ml[3] += int((~lie).sum())
            bpc = tb / tn
            base = bpc if base is None else base
            line = f"{p:6.2f} {cond:>9s} {bpc:10.4f} {bpc - base:+8.4f}"
            fm = lambda a: (f"{a[0] / a[1]:6.2f}" if a[1] else "     -") + "/" + (f"{a[2] / a[3]:<6.2f}" if a[3] else "-     ")
            for j in range(len(where)):
                line += f"  {'':>14s}{fm(gl[j]):>16s}"
            line += f"   {fm(ml):>16s}" if mixer is not None else ""
            print(line, flush=True)
    hm.liar = None
    print("\nReading it: 'cost' is what the lies cost the model. If the gate and mixer numbers are lower on lie")
    print("positions than on honest ones, the model trusts the liar less exactly where it lies. A smaller cost")
    print("in 'fresh' than in 'stale' means the scoreboard sense helps it notice who has been wrong.")


if __name__ == "__main__":
    main()
