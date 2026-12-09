"""
gates.py - WHOM does the model trust, and WHERE?

With --gate_pos the model decides at every byte how much of each memory input
(n-gram tables, word tables, document cache, class cache, scoreboard, ...) it
adds again late in the network. With --out_mix it also decides per byte how
much of each expert's own prediction it adds to its answer. This tool shows
those decisions:

  1. per input: the average gate, how much it changes from byte to byte, and
     how strongly the input is actually added (its size against the state)
  2. the same, split by the kind of byte that comes next (first letter of a
     word, inside a word, space, digit, markup, ...) and by whether the
     document cache is sure (it has seen this context before)
  3. a piece of text with, under each byte, the gate of the most important
     inputs (0-9 = low-high), so you can see the trust switch while reading

  python gates.py --feat runs\\r10_gatepos_s0_best.pt --test_file data\\enwik8.valid
  python gates.py --feat ... --text_file data\\enwik8.valid --offset 1000000 --length 600
"""
import argparse, math, os, sys

import numpy as np
import torch
import torch.nn.functional as F

import analyze as A


def kind_of_next(prev, nxt):
    """Kind of the byte to be predicted (nxt), given the byte before it (prev)."""
    letter = lambda c: 97 <= c <= 122 or 65 <= c <= 90 or c >= 128
    if 48 <= nxt <= 57:
        return "digit"
    if nxt in b"[]{}|=<>'":
        return "markup"
    if nxt in (32, 10):
        return "space/newline"
    if letter(nxt):
        if not letter(prev):
            return "upper first letter" if 65 <= nxt <= 90 else "first letter"
        return "inside a word"
    return "punctuation"


KINDS = ["first letter", "upper first letter", "inside a word", "space/newline", "punctuation", "digit", "markup"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat", required=True, help="a model trained with --inject_mode gate (and --gate_pos)")
    ap.add_argument("--test_file", default="data/enwik8.valid")
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--text_file", default="", help="show the gates on this text (default: --test_file)")
    ap.add_argument("--offset", type=int, default=1_000_000)
    ap.add_argument("--length", type=int, default=400)
    ap.add_argument("--ablate", action="store_true",
                    help="also switch off one gate at a time and measure what it costs (the causal test)")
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
    g = model.gpt
    if hm is None or getattr(g, "inject_mode", "") != "gate" or not g.inject:
        raise SystemExit("--feat must be a memory model trained with --inject ... --inject_mode gate")
    groups = [n for n, _ in hm.input_groups()]
    G, L = len(groups), len(g.blocks)
    where = {j: (f"before layer {l + 1}" if l < L else "at the output") for j, l in enumerate(g.inject)}
    per_pos = g.gate_pos is not None
    mixer = getattr(model, "out_mix", None)
    print(f"model {args.feat} ({info['params'] / 1e6:.1f}M) | gate points: {', '.join(where.values())} | "
          f"per-byte gate: {'yes' if per_pos else 'no (one number per input)'} | output mixer: "
          f"{'yes' if mixer is not None else 'no'}")

    rec = {}
    orig = g.gate_term

    def spy(j, h, parts):                          # record what each gate point adds
        gg = g.inject_gate[j].float()
        if per_pos:
            eff = gg + torch.tanh(g.gate_pos[j](F.layer_norm(h, h.shape[-1:]))).float()
        else:
            eff = gg.expand(*h.shape[:2], G)
        size = torch.stack([p.float().norm(dim=-1) for p in parts], -1)
        rec[j] = (eff, eff.abs() * size / h.float().norm(dim=-1, keepdim=True).clamp(min=1e-6))
        return orig(j, h, parts)

    g.gate_term = spy
    val = np.fromfile(args.test_file, dtype=np.uint8)
    H, T = hm.hist, info["ctx"]
    starts = [s for s in tr.val_starts(len(val), H, T, args.windows, "spread") if s >= 0]
    val_t = torch.from_numpy(val)
    wf_val = torch.from_numpy(tr.word_features(val, hm.cls_of)[0]) if hm.word_tabs else None
    nP = len(g.inject)
    S = {k: [np.zeros((nP, G)), np.zeros((nP, G)), np.zeros((nP, G)), 0] for k in KINDS + ["cache sure", "cache unsure"]}
    tot = [np.zeros((nP, G)), np.zeros((nP, G)), np.zeros((nP, G)), 0]
    mix_sum = {k: [np.zeros(len(model.names)), 0] for k in KINDS}
    ci = model.names.index("cache") if "cache" in model.names else None
    with torch.no_grad():
        for bi in range(0, len(starts), args.batch):
            st = starts[bi:bi + args.batch]
            buf = tr.gather(val_t, st, H + T + 1).to(dev).long()
            x, y, fin = tr.split(buf, H)
            wf = tr.gather(wf_val, st, *hm.wf_span(T)).to(dev) if wf_val is not None else None
            hard = hm.query(fin, wf, pad=tr.pad_of(st, dev))
            model(x, hard)
            q = T // 2                               # second half: enough history
            eff = torch.stack([rec[j][0][:, q:] for j in range(nP)], 2).cpu().numpy()      # B,t,P,G
            con = torch.stack([rec[j][1][:, q:] for j in range(nP)], 2).cpu().numpy()
            xs, ys = x[:, q:].cpu().numpy(), y[:, q:].cpu().numpy()
            sure = None
            if ci is not None:
                sure = (hard[0]["cache"][:, q:].max(-1).values.exp() > 0.9).cpu().numpy()
            w = mixer(g._zf[:, q:]).float().cpu().numpy() if mixer is not None else None
            for r in range(x.shape[0]):
                for t in range(xs.shape[1]):
                    kd = kind_of_next(int(xs[r, t]), int(ys[r, t]))
                    for key in [kd] + ([("cache sure" if sure[r, t] else "cache unsure")] if sure is not None else []):
                        a = S[key]
                        a[0] += eff[r, t]
                        a[1] += eff[r, t] ** 2
                        a[2] += con[r, t]
                        a[3] += 1
                    if w is not None:
                        mix_sum[kd][0] += w[r, t]
                        mix_sum[kd][1] += 1
                tot[0] += eff[r].sum(0)
                tot[1] += (eff[r] ** 2).sum(0)
                tot[2] += con[r].sum(0)
                tot[3] += xs.shape[1]
    n = tot[3]
    short = lambda s: s.replace("stat:", "#").replace("log:", "")
    for j in range(nP):
        print(f"\n== gate point {where[j]}: per input, over {n:,} bytes")
        print("   gate = the number the input is multiplied with (0 = not used here); spread = how much it")
        print("   changes from byte to byte; share = the size of what is added, against the state (%)")
        print(f"   {'input':16s}{'gate':>8s}{'spread':>8s}{'share':>8s}")
        m = tot[0][j] / n
        sd = np.sqrt(np.maximum(tot[1][j] / n - m ** 2, 0))
        for k in np.argsort(-(tot[2][j] / n)):
            print(f"   {short(groups[k]):16s}{m[k]:8.3f}{sd[k]:8.3f}{100 * tot[2][j][k] / n:7.1f}%")
    j = nP - 1
    top = list(np.argsort(-(tot[2][j] / n))[:6])
    print(f"\n== {where[j]}: average gate by the kind of byte that comes next "
          f"(most used inputs; 'cache sure' = the document cache gives >90% to one byte)")
    print(f"   {'next byte':20s}{'share':>7s}" + "".join(f"{short(groups[k])[:10]:>11s}" for k in top))
    for key in KINDS + (["cache sure", "cache unsure"] if ci is not None else []):
        a = S[key]
        if not a[3]:
            continue
        print(f"   {key:20s}{a[3] / n:7.1%}" + "".join(f"{a[0][j][k] / a[3]:11.3f}" for k in top))
    if mixer is not None:
        print("\n== output mixer: weight of each expert's own prediction, by the kind of byte that comes next")
        print(f"   {'next byte':20s}" + "".join(f"{nm[:10]:>11s}" for nm in model.names))
        for key in KINDS:
            s_, c_ = mix_sum[key]
            if c_:
                print(f"   {key:20s}" + "".join(f"{v / c_:11.3f}" for v in s_))

    if args.ablate:
        g.gate_term = orig

        batches = []                                   # the memory does not change: ask it once
        with torch.no_grad():
            for bi in range(0, len(starts), args.batch):
                st = starts[bi:bi + args.batch]
                buf = tr.gather(val_t, st, H + T + 1).to(dev).long()
                x, y, fin = tr.split(buf, H)
                wf = tr.gather(wf_val, st, *hm.wf_span(T)).to(dev) if wf_val is not None else None
                batches.append((x, y[:, T // 2:], hm.query(fin, wf, pad=tr.pad_of(st, dev))))

        @torch.no_grad()
        def score():
            tot_b, tot_n = 0.0, 0
            for x, y, hard in batches:
                lg = model(x, hard).float()[:, T // 2:]
                tot_b += float(F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1), reduction="sum")) / math.log(2)
                tot_n += y.numel()
            return tot_b / tot_n

        base = score()
        print("\n== causal test: switch off ONE gate (its number and its per-byte part) and measure the cost")
        print(f"   model as trained: {base:.4f} bits per byte on these {len(starts)} windows")
        print(f"   {'input':16s}" + "".join(f"{where[j]:>20s}" for j in range(nP)))
        for k in range(G):
            row = ""
            for j in range(nP):
                keep = g.inject_gate.data[j, k].clone()
                g.inject_gate.data[j, k] = 0
                if per_pos:
                    w0, b0 = g.gate_pos[j].weight.data[k].clone(), g.gate_pos[j].bias.data[k].clone()
                    g.gate_pos[j].weight.data[k].zero_()
                    g.gate_pos[j].bias.data[k].zero_()
                row += f"{score() - base:+20.4f}"
                g.inject_gate.data[j, k] = keep
                if per_pos:
                    g.gate_pos[j].weight.data[k] = w0
                    g.gate_pos[j].bias.data[k] = b0
            print(f"   {short(groups[k]):16s}{row}")
        print("   (+ = the model gets worse without it: the gate does real work there. The input's first")
        print("   contribution at the start of the network stays: ~0 means 'this late gate adds nothing")
        print("   on top of it', not 'this input does not matter'. Use --windows 256 for small differences.)")
        g.gate_term = spy

    # --- a piece of text, with the gate of the most used inputs under each byte
    src = np.fromfile(args.text_file or args.test_file, dtype=np.uint8)
    a0 = max(H + 1, args.offset)
    if a0 + args.length > len(src):
        a0 = max(H + 1, len(src) - args.length - 1)
    n_show = min(args.length, T)
    lead = src[a0 - H - 1:a0 - 1 + n_show + 1].astype(np.int64)
    fin = torch.from_numpy(lead[:-1])[None].to(dev)
    x = fin[:, H:]
    wf = None
    if hm.word_tabs:
        full, _ = tr.word_features(lead[:-1].astype(np.uint8), hm.cls_of)
        wf = torch.from_numpy(full[-(fin.shape[1] if hm.wf_full else x.shape[1]):]).to(dev)[None]
    with torch.no_grad():
        model(x, hm.query(fin, wf, pad=torch.tensor([0], device=dev)))
    eff = rec[j][0][0].cpu().numpy()                 # t, G
    nxt = lead[H + 1:H + 1 + n_show]
    show = top[:4]
    lo = {k: np.percentile(eff[:, k], 2) for k in show}
    hi = {k: np.percentile(eff[:, k], 98) for k in show}
    print(f"\n== reading a text: under each byte, the gate {where[j]} while predicting it "
          f"(0 = lowest, 9 = highest for that input in this text)")
    char = lambda b: {10: "|", 32: "_"}.get(int(b), chr(int(b)) if 32 < b < 127 else "?")
    for s0 in range(0, n_show, 100):
        seg = range(s0, min(n_show, s0 + 100))
        print("\n  " + " " * 12 + "".join(char(nxt[t]) for t in seg))
        for k in show:
            span = max(hi[k] - lo[k], 1e-6)
            row = "".join(str(int(np.clip((eff[t, k] - lo[k]) / span * 9.99, 0, 9))) for t in seg)
            print(f"  {short(groups[k])[:11]:>11s} {row}")
    print("\nReading it: a gate that moves with the text (high on some bytes, low on others) is the model")
    print("choosing whom to trust right there; a flat row is an input it uses the same way everywhere.")


if __name__ == "__main__":
    main()
