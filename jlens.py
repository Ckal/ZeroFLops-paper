"""
jlens.py - a Jacobian lens for our byte model: what is each layer "thinking of"?

Idea (after Anthropic's J-lens, "A global workspace in language models", 2026):
for every byte b and every distance k, find the direction in a layer's hidden
state that makes the model more likely to write b, k bytes from now. It is the
gradient of "log-probability of b at position t+k" with respect to the layer's
state at position t, averaged over many texts. Reading a layer through these
directions shows which coming letters it already holds - also ones several
steps ahead, which the plain logit lens cannot show.

  1. LEARN the directions on validation text (a few minutes on the GPU)
  2. MEASURE, per layer and distance: how often the lens's top byte is the
     byte that really comes k steps later ("how far ahead does each layer think")
  3. SHOW a text: under each line, what chosen layers expect 1, 2, 4 bytes ahead

  python jlens.py --feat runs\\p_e8l_cache_best.pt --alone runs\\p_e8f_alone_best.pt ^
      --test_file data\\enwik8.valid --text "The capital of France is Paris. The capital of"

The directions are saved (jlens_<model>.pt) and reused on the next call with
the same --ks. A first-order view: it says what a layer's state points
towards, not what the model will finally do; compare layers, not absolutes.
"""
import argparse, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

import analyze as A

LN2 = math.log(2)


def show(b):
    c = chr(b)
    return {"\n": "|", " ": "_", "\t": "~"}.get(c, c if 32 < b < 127 else "?")


def window_batch(tr, hm, val_t, wf_val, starts, H, T, dev):
    buf = tr.gather(val_t, starts, H + T + 1).to(dev).long()
    x, y, fin = tr.split(buf, H)
    hard = None
    if hm is not None:
        wf = tr.gather(wf_val, starts, *hm.wf_span(T)).to(dev) if wf_val is not None else None
        hard = hm.query(fin, wf, pad=tr.pad_of(starts, dev))
    return x, y, hard


def cut(hard, n):
    if hard is None:
        return None
    logs, stats = hard
    return {k: v[:, :n] for k, v in logs.items()}, stats[:, :n]


def learn(model, tr, hm, val_t, wf_val, starts, H, T, ks, dev, chunk=32):
    """J[l, k, b] = mean over windows of d log p(byte b at t0+k) / d h_l(t0); also
    the mean state mu[l] at t0 and the mean log-probabilities bias[k, b]."""
    K = max(ks)
    t0 = min(T - K - 1, 3 * T // 4)
    n = t0 + K + 1
    L1 = len(getattr(model.gpt, "order", model.gpt.blocks)) + 1     # one row per layer pass (--loop)
    d = model.gpt.tok.weight.shape[1]
    J = torch.zeros(L1, len(ks), 256, d, device=dev)
    mu = torch.zeros(L1, d, device=dev)
    bias = torch.zeros(len(ks), 256, device=dev)
    eye = torch.eye(256, device=dev)
    N, t_start = 0, time.time()
    for bi in range(0, len(starts), 16):
        st = starts[bi:bi + 16]
        x, _, hard = window_batch(tr, hm, val_t, wf_val, st, H, T, dev)
        x, hard = x[:, :n], cut(hard, n)
        hs = A.internals(model, x, hard, grad=True)
        lg = F.log_softmax(A.final_logits(model, hs[-1], hard[0] if hard else None).float(), -1)
        B = x.shape[0]
        with torch.no_grad():
            for l in range(L1):
                mu[l] += hs[l][:, t0].float().sum(0)
        for ki, k in enumerate(ks):
            out = lg[:, t0 + k - 1]                       # predicts the byte at t0 + k
            bias[ki] += out.detach().sum(0)
            for c0 in range(0, 256, chunk):
                go = eye[c0:c0 + chunk][:, None, :].expand(-1, B, -1)
                gr = torch.autograd.grad(out, hs, grad_outputs=go, retain_graph=True, is_grads_batched=True,
                                         allow_unused=True)
                for l, g in enumerate(gr):
                    if g is not None:
                        J[l, ki, c0:c0 + chunk] += g[:, :, t0].float().sum(1)
        N += B
        del hs, lg
        if bi == 0:
            per = time.time() - t_start
            print(f"  learning the lens: about {per * len(starts) / 16 / 60:.1f} min", flush=True)
    return J / N, mu / N, bias / N, t0


@torch.no_grad()
def read(J, mu, bias, h, l, ki):
    """Lens scores (first-order estimate of log p) for all 256 bytes: (..., 256)."""
    return bias[ki] + (h.float() - mu[l]) @ J[l, ki].t()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat", default="", help="a model trained with the memory")
    ap.add_argument("--alone", default="", help="a plain model, for comparison")
    ap.add_argument("--test_file", required=True, help="validation text: learns and measures the lens")
    ap.add_argument("--ks", default="1,2,4,8", help="distances (bytes ahead) the lens looks")
    ap.add_argument("--learn_windows", type=int, default=128)
    ap.add_argument("--measure_windows", type=int, default=128)
    ap.add_argument("--text", default="", help="a text to show (\\n = line break)")
    ap.add_argument("--text_file", default="", help="or a file: with --offset/--length")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--length", type=int, default=0)
    ap.add_argument("--show_layers", default="", help="layers to show under the text (default: 4 of them)")
    ap.add_argument("--relearn", action="store_true", help="learn the directions again")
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
    ks = [int(k) for k in args.ks.split(",")]
    val = np.fromfile(args.test_file, dtype=np.uint8)
    val_t = torch.from_numpy(val)
    torch.manual_seed(0)

    lenses = {}
    for name, path in (("memory", args.feat), ("plain", args.alone)):
        if not path:
            continue
        model, hm, info = A.load_model(tr, path, "", dev)
        if (name == "memory") != (hm is not None):
            raise SystemExit(f"--{'feat' if name == 'memory' else 'alone'} {path}: wrong kind of model")
        for p in model.parameters():
            p.requires_grad_(False)
        T, H = info["ctx"], (hm.hist if hm is not None else 1)
        wf_val = torch.from_numpy(tr.word_features(val, hm.cls_of)[0]) if hm is not None and hm.word_tabs else None
        starts = [s for s in tr.val_starts(len(val), H, T, args.learn_windows + args.measure_windows, "spread")
                  if s >= 0]
        learn_st, meas_st = starts[0::2], starts[1::2]
        cache = os.path.join(os.path.dirname(os.path.abspath(path)),
                             f"jlens_{os.path.basename(path)[:-3]}_{'-'.join(map(str, ks))}.pt")
        if os.path.exists(cache) and not args.relearn:
            J, mu, bias, t0 = (lambda d: (d["J"].to(dev), d["mu"].to(dev), d["bias"].to(dev), d["t0"]))(
                torch.load(cache, map_location=dev))
            print(f"{name}: lens loaded from {cache}")
        else:
            print(f"{name}: {path} ({info['params'] / 1e6:.1f}M, {info['layers']} layers)")
            J, mu, bias, t0 = learn(model, tr, hm, val_t, wf_val, learn_st, H, T, ks, dev)
            torch.save(dict(J=J.cpu(), mu=mu.cpu(), bias=bias.cpu(), t0=t0, ks=ks), cache)
            print(f"  saved -> {cache}")
        L1 = J.shape[0]
        # 1) how often the lens's top byte is the byte that really comes k steps later
        # 2) how many bits about that byte the layer's state adds to the plain guess (the mean
        #    log-probabilities), with the lens signal scaled by s; s is chosen on the first half
        #    of the measuring windows and the gain reported on the second half
        scales = [1.0, 3.0, 10.0, 30.0, 100.0]
        hit = torch.zeros(L1, len(ks))
        hit_prior = torch.zeros(len(ks))
        gain = torch.zeros(2, len(scales), L1, len(ks))
        heads = list(getattr(model.gpt, "mtp_heads", []))     # --mtp: heads for bytes 2..K ahead
        g_mtp = torch.full((L1, len(ks)), float("nan"))       # every layer read by the model's own heads
        for ki, k in enumerate(ks):
            if k == 1 or 2 <= k <= len(heads) + 1:
                g_mtp[:, ki] = 0.0
        cnt, cnt_h = 0, [0, 0]
        for bi in range(0, len(meas_st), 16):
            st = meas_st[bi:bi + 16]
            half = 0 if bi < len(meas_st) // 2 else 1
            x, y, hard = window_batch(tr, hm, val_t, wf_val, st, H, T, dev)
            hs = A.internals(model, x, hard)
            pos = torch.arange(T // 2, T - max(ks), device=dev)
            for ki, k in enumerate(ks):
                truth = y[:, pos + k - 1]
                hit_prior[ki] += float((bias[ki].argmax() == truth).sum())
                base_lp = F.log_softmax(bias[ki], -1)[truth]
                for l in range(L1):
                    sig = (hs[l][:, pos].float() - mu[l]) @ J[l, ki].t()
                    hit[l, ki] += float(((bias[ki] + sig).argmax(-1) == truth).sum())
                    for si, sc in enumerate(scales):
                        lp = F.log_softmax(bias[ki] + sc * sig, -1).gather(-1, truth[..., None]).squeeze(-1)
                        gain[half, si, l, ki] += float((lp - base_lp).sum()) / LN2
                if k == 1 or 2 <= k <= len(heads) + 1:       # the same trained reader at every layer
                    for l in range(L1):
                        hl = hs[l][:, pos]
                        if k == 1:
                            lg = A.final_logits(model, hl, {n: v[:, pos] for n, v in hard[0].items()}
                                                if hard is not None else None)
                        else:
                            lg = heads[k - 2](model.gpt.ln(hl))
                        lp = F.log_softmax(lg.float(), -1).gather(-1, truth[..., None]).squeeze(-1)
                        g_mtp[l, ki] += float((lp - base_lp).sum()) / LN2
            n_b = x.shape[0] * len(pos)
            cnt += n_b
            cnt_h[half] += n_b
        g0, g1 = gain[0] / max(1, cnt_h[0]), gain[1] / max(1, cnt_h[1])
        best_s = g0.argmax(0)                                         # (L1, K)
        g_rep = g1.gather(0, best_s[None]).squeeze(0)
        lenses[name] = (model, hm, info, J, mu, bias, hit / cnt, hit_prior / cnt, g_rep,
                        torch.tensor(scales)[best_s], g_mtp / cnt)

    print("\nA) How often a layer's lens names the byte that really comes k bytes later")
    print("   (always guessing the most common byte gives the 'guess' row)")
    print("B) Bits per byte the layer's state adds about that byte, beyond the plain guess")
    print("   (0 = the layer holds nothing about it yet; more = it already 'thinks' of it)\n")
    for name, (model, hm, info, J, mu, bias, acc, prior, g_rep, sc, g_mtp) in lenses.items():
        print(f"{name} model".ljust(14) + "".join(f"{'A k=' + str(k):>9s}" for k in ks) + "   " +
              "".join(f"{'B k=' + str(k):>9s}" for k in ks))
        print("  guess".ljust(14) + "".join(f"{float(v):9.1%}" for v in prior))
        for l in range(acc.shape[0]):
            print(f"  layer {l:2d}".ljust(14) + "".join(f"{float(v):9.1%}" for v in acc[l]) + "   " +
                  "".join(f"{float(v):9.3f}" for v in g_rep[l]))
        if not torch.isnan(g_mtp).all():
            print("\nC) The same question, but every layer is read by the model's OWN trained readers: the")
            print("   output head for k=1, the predict-ahead heads (--mtp) for k=2..4. The same instrument at")
            print("   every depth, so the rows can be compared; B's last row is 0 for k>1 only because the last")
            print("   state feeds no later byte through attention, not because it holds nothing.")
            print(f"{name} model".ljust(14) + " " * 9 * len(ks) + "   " + "".join(f"{'C k=' + str(k):>9s}" for k in ks))
            for l in range(g_mtp.shape[0]):
                print(f"  layer {l:2d}".ljust(14) + " " * 9 * len(ks) + "   " +
                      "".join(f"{'':>9s}" if torch.isnan(v) else f"{float(v):9.3f}" for v in g_mtp[l]))
        print()

    text = b""
    if args.text_file:
        with open(args.text_file, "rb") as f:
            f.seek(args.offset)
            text = f.read(args.length or 2000)
    elif args.text:
        text = args.text.replace("\\n", "\n").encode("utf-8")
    if not text:
        return
    for name, (model, hm, info, J, mu, bias, acc, prior, g_rep, sc, g_mtp) in lenses.items():
        T = info["ctx"]
        Hh = hm.hist if hm is not None else 1
        b = list(text)[-(T + 1):]
        fin = torch.tensor([32] * Hh + b[:-1], device=dev)[None]
        x = fin[:, Hh:]
        hard = None
        if hm is not None:
            wf = None
            if hm.word_tabs:
                full, _ = tr.word_features(np.array([32] * Hh + b[:-1], dtype=np.uint8), hm.cls_of)
                wf = torch.from_numpy(full[-(fin.shape[1] if hm.wf_full else x.shape[1]):]).to(dev)[None]
            hard = hm.query(fin, wf, pad=torch.tensor([Hh], device=dev))
        hs = A.internals(model, x, hard)
        L1 = len(hs)
        layers = [int(v) for v in args.show_layers.split(",")] if args.show_layers else \
            sorted({0, L1 // 3, 2 * L1 // 3, L1 - 1})
        n = x.shape[1]
        print(f"\n{name} model reading the text. Each row: the byte the layer expects k bytes later,")
        print("written under the position where that byte would appear ('.' = no clear favourite).\n")
        for s0 in range(0, n, 100):
            seg = range(s0, min(n, s0 + 100))
            print("  text".ljust(12) + "".join(show(b[i + 1]) for i in seg))
            for k in [k for k in ks if k <= 4]:
                ki = ks.index(k)
                for l in layers:
                    sc = read(J, mu, bias, hs[l][0], l, ki)
                    p = F.softmax(sc, -1)
                    top, arg = p.max(-1)
                    row = ""
                    for i in seg:
                        src = i - (k - 1)                 # the position whose state predicts byte i+1
                        row += show(int(arg[src])) if src >= 0 and float(top[src]) > 0.3 else "."
                    print(f"  L{l:<2d} k={k}".ljust(12) + row)
            print()


if __name__ == "__main__":
    main()
