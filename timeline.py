"""
timeline.py - the KPIs beyond loss, on every snapshot of a run: how the model changes inside.

For each checkpoint (wildcards allowed), on the same validation windows:
  bpc          bits per byte, all bytes
  first        bits per byte on first letters of words (the real decisions)
  other        bits per byte on all other bytes
  nomem        bits per byte with the memory switched OFF (all experts uniform, no counts):
               what the weights can do alone - their own skill and knowledge
  reliance     nomem - bpc: how much the model leans on its memory. If it FALLS while bpc
               falls, knowledge moves from the tables into the weights (consolidation).
  first_nomem  first letters without memory

  python timeline.py --feat "runs\\platinum_step*.pt" runs\\platinum_best.pt
  python timeline.py --feat "runs\\gold_step*.pt" runs\\gold_best.pt --windows 2048

Writes <out>.csv and <out>.png (one panel per KPI over the training steps) and prints a table.
Consolidation in bits (deleting a slice of the memory) is knowledge_test.py; the workspace is
workspace.py - both on the same snapshots.
"""
import argparse, glob, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def natural(p):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat", nargs="+", required=True, help="checkpoints (wildcards allowed, in quotes)")
    ap.add_argument("--val", default="data/enwik8.valid")
    ap.add_argument("--windows", type=int, default=1024, help="validation windows (the same for every snapshot)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="", help="file name without extension (default: runs/timeline_<first name>)")
    ap.add_argument("--device", default="")
    args = ap.parse_args()
    import torch
    sys.path.insert(0, HERE)
    import hard_residual_lm as tr
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    feats = []
    for f in args.feat:
        g = sorted(glob.glob(f), key=natural)
        feats += [x for x in (g or [f]) if x not in feats]
    if not feats:
        raise SystemExit("no checkpoints found")
    val = np.fromfile(args.val, dtype=np.uint8)
    rows = []
    for path in feats:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        a = argparse.Namespace(**ck["args"])
        hp = ck.get("hard_path") and os.path.join(os.path.dirname(os.path.abspath(path)), ck["hard_path"])
        hm = tr.HardModel.load(hp, dev).set_runtime(a) if hp else None
        a.dropout = 0.0
        model = tr.build_model(a, hm)
        model.load_state_dict(ck["model"])
        model.to(dev).eval()
        H = hm.hist if hm is not None else 1
        T = a.ctx
        wf = torch.from_numpy(tr.word_features(val, hm.cls_of)[0]) if hm is not None and hm.word_tabs else None
        V = dict(data=torch.from_numpy(val), wf=wf, H=H,
                 starts=tr.val_starts(len(val), H, T, args.windows, "spread"))
        ea = argparse.Namespace(ctx=T, batch=args.batch, device=dev, device_type="cuda" if dev.startswith("cuda") else "cpu",
                                amp=dev.startswith("cuda"), loo_eval=False)
        d = tr.evaluate_detail(model, hm, V, ea)
        r = dict(ckpt=os.path.basename(path), step=ck.get("step"), bpc=d["bpc"], first=d["word_start"], other=d["rest"])
        if hm is not None:                                   # the same windows, memory switched off
            orig = hm.query

            def blank(*q, **k):
                logs, st = orig(*q, **k)
                u = tr.Logs({n: torch.full_like(v, -float(np.log(256))) for n, v in logs.items()})
                return u, torch.zeros_like(st)
            hm.query = blank
            dn = tr.evaluate_detail(model, hm, V, ea)
            hm.query = orig
            r.update(nomem=dn["bpc"], first_nomem=dn["word_start"], reliance=dn["bpc"] - d["bpc"])
        rows.append(r)
        print(f"  {r['ckpt']:36s} step {str(r['step']):>8s}  bpc {r['bpc']:.4f}  first {r['first']:.3f}  "
              f"other {r['other']:.3f}" + (f"  no memory {r['nomem']:.4f}  reliance {r['reliance']:+.4f}"
                                           if 'nomem' in r else ""), flush=True)
        del model, hm
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
    out = args.out or os.path.join("runs", "timeline_" + re.sub(r"_step\d+|_best", "", os.path.splitext(rows[0]["ckpt"])[0]))
    keys = ["ckpt", "step", "bpc", "first", "other", "nomem", "first_nomem", "reliance"]
    with open(out + ".csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    pts = [r for r in rows if r["step"] is not None]
    if len(pts) >= 2:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            pts.sort(key=lambda r: r["step"])
            x = [r["step"] for r in pts]
            panels = [("bpc", "all bytes"), ("first", "first letters"), ("other", "other bytes")]
            if "nomem" in pts[0]:
                panels += [("nomem", "memory OFF (weights alone)"), ("reliance", "reliance on the memory")]
            fig, axs = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.4))
            for ax, (k, title) in zip(np.atleast_1d(axs), panels):
                ax.plot(x, [r[k] for r in pts], marker="o", ms=3, lw=1.5, color="#2a6f97")
                ax.set_title(title, fontsize=10)
                ax.set_xlabel("training step")
                ax.grid(alpha=0.3)
            axs[0].set_ylabel("bits per byte")
            fig.tight_layout()
            fig.savefig(out + ".png", dpi=130)
        except Exception as e:                               # no matplotlib: the csv is enough
            print(f"  (no picture: {type(e).__name__})")
    print(f"\n-> {out}.csv" + (f" and {out}.png" if len(pts) >= 2 else ""))
    print("reliance = bits without memory minus bits with it. Falling reliance with falling bpc: "
          "the weights take over knowledge from the tables (consolidation).")


if __name__ == "__main__":
    main()
