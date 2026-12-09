"""
paper_report.py - collect everything for the paper into one folder.

Reads what the runs left behind and writes paper/report.md (open it in any
Markdown viewer, VS Code or GitHub) plus figures in paper/figures/:

  - the long runs: parameters, steps, hours, test score, test score while
    learning while reading, next byte right, first letters
    (from runs/<tag>.csv and runs/<tag>_result.json)
  - the learning curves of those runs        -> figures/curves.png
  - the published enwik8 results for comparison
  - every A/B round (the results.md of each ab* folder)
  - the analysis pictures of analyze.py (runs/analysis_*/)  -> figures/

  python paper_report.py
  python paper_report.py --runs p_e8f_cache p_e8l_cache silver gold --dyn silver=0.9740 p_e8l_cache=0.9795

--runs: the run tags (file names in runs/ without .csv). Default: every
p_e8*.csv plus silver, silver12, gold if they exist.
--dyn: scores with learning while reading typed in by hand, if no
<tag>_eval.json with one exists (an eval run with --tag <tag>_dyn writes one).
"""
import argparse, csv, glob, json, os, shutil, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))

PUBLISHED = [("Transformer (Al-Rfou et al. 2018)", "41M", "1.11", ""),
             ("Transformer-XL (Dai et al. 2019)", "41M", "1.06", ""),
             ("Adaptive Span (Sukhbaatar et al. 2019)", "39M", "1.02", ""),
             ("Transformer-XL", "88M", "1.03", ""),
             ("Expire-Span (Sukhbaatar et al. 2021)", "38M", "0.99", ""),
             ("Transformer-LS (Zhu et al. 2021)", "44M", "0.99", ""),
             ("Feedback Transformer (Fan et al. 2020)", "77M", "0.96", ""),
             ("Transformer-XL", "277M", "0.99", "0.94")]


def read_csv(path):
    with open(path, newline="") as f:
        rows = {int(r["step"]): r for r in csv.DictReader(f) if (r.get("step") or "").strip().isdigit()}
    return [rows[k] for k in sorted(rows)]


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def find_dyn(runs_dir, tag):
    """A score with learning while reading from an eval json, if one was written."""
    for name in (f"{tag}_dyn_eval.json", f"{tag}_eval.json", f"p_dyn__{tag[2:] if tag.startswith('p_') else tag}_eval.json"):
        e = load_json(os.path.join(runs_dir, name))
        if e.get("bpc_dyn") is not None:
            return e["bpc_dyn"], e.get("dyn") or {}
    return None, {}


def f4(v):
    return "" if v is None else f"{v:.4f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--dyn", nargs="*", default=[], help="tag=score, e.g. silver=0.9740")
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--out", default="paper")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    os.chdir(HERE)
    rd, out = args.runs_dir, args.out
    figs = os.path.join(out, "figures")
    os.makedirs(figs, exist_ok=True)
    tags = args.runs
    if tags is None:
        tags = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(rd, "p_e8*.csv")))
        tags += [t for t in ("silver", "silver12", "gold", "gold12") if os.path.exists(os.path.join(rd, t + ".csv"))]
    manual = {}
    for d in args.dyn:
        k, v = d.split("=")
        manual[k] = float(v)

    rows, curves = [], {}
    for tag in tags:
        p = os.path.join(rd, tag + ".csv")
        if not os.path.exists(p):
            print(f"  skipped {tag}: no {p}")
            continue
        log = read_csv(p)
        if not log:
            continue
        curves[tag] = [(int(r["step"]), float(r["val_bpc"])) for r in log if r.get("val_bpc") not in ("", None)]
        r = load_json(os.path.join(rd, tag + "_result.json"))
        a = r.get("args", {})
        ex = r.get("experts")
        dyn, dset = find_dyn(rd, tag)
        if tag in manual:
            dyn, dset = manual[tag], {"note": "typed in"}
        rows.append(dict(
            run=tag, memory="" if ex is None else ("none" if not ex else "yes"),
            params=r.get("params"), layers=a.get("layers"), steps=int(log[-1]["step"]),
            hours=float(log[-1]["seconds"]) / 3600, best_val=r.get("best_val"),
            test=r.get("test"), dyn=dyn, acc=r.get("test_acc"), first=r.get("test_word_start"),
            table_entries=r.get("table_entries")))
    md = ["# ZeroFLops: results for the paper", "",
          f"Built {time.strftime('%Y-%m-%d %H:%M')} by paper_report.py. Bits per byte on enwik8, lower is better. "
          "Loss in nats = bits × 0.693; perplexity per byte = 2^bits.", "",
          "## Long runs (test set, every byte)", "",
          "| run | memory | parameters | layers | steps | hours | best val | **test** | test, learning while reading "
          "| next byte right | first letters | table entries |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        par = "" if r["params"] is None else "%.1fM" % (r["params"] / 1e6)
        acc = "" if r["acc"] is None else "%.1f%%" % (100 * r["acc"])
        ent = "" if not r["table_entries"] else "%.0fM" % (r["table_entries"] / 1e6)
        md.append("| %s | %s | %s | %s | %s | %.1f | %s | %s | %s | %s | %s | %s |" % (
            r["run"], r["memory"], par, r["layers"] or "", f"{r['steps']:,}", r["hours"], f4(r["best_val"]),
            ("**%s**" % f4(r["test"])) if r["test"] is not None else "", f4(r["dyn"]), acc, f4(r["first"]), ent))
    if not rows:
        md.append("| (no runs found) |")
    md += ["", "Runs without a test number: the test was not scored at the end (score it with "
           "`hard_residual_lm.py --mode eval --ckpt runs/<tag>_best.pt --test_file data/enwik8.test --slide_eval --tag <tag>`).",
           "", "## Published results on the same test set (trained on enwik8 only)", "",
           "| model | parameters | test | with dynamic evaluation |", "|---|---|---|---|"]
    md += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in PUBLISHED]

    try:                                               # learning curves
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
        for tag, pts in curves.items():
            pts = [(s, v) for s, v in pts if s > 0]
            if pts:
                ax.plot([s for s, _ in pts], [v for _, v in pts], label=tag, linewidth=1.6)
        ax.set_xscale("log")
        ax.set_xlabel("training steps")
        ax.set_ylabel("validation bits per byte (during training)")
        ax.set_title("Learning curves")
        lo = min((v for pts in curves.values() for s, v in pts if s > 0), default=1.0)
        ax.set_ylim(lo - 0.02, lo + 0.35)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(figs, "curves.png"))
        md += ["", "## Learning curves", "", "![learning curves](figures/curves.png)"]
    except Exception as e:
        md += ["", f"(learning curves not drawn: {type(e).__name__}: {e})"]

    abs_ = sorted(glob.glob("ab*/results.md"))
    if abs_:
        md += ["", "## A/B rounds (20,000-step tests, validation set)", ""]
        for p in abs_:
            text = open(p, encoding="utf-8").read().strip().splitlines()
            md += [f"### {os.path.dirname(p)}", ""] + [l for l in text if not l.startswith("# ")] + [""]

    for d in sorted(glob.glob(os.path.join(rd, "analysis_*"))):
        pngs = sorted(glob.glob(os.path.join(d, "*.png")))
        if not pngs:
            continue
        name = os.path.basename(d)
        os.makedirs(os.path.join(figs, name), exist_ok=True)
        md += ["", f"## Analysis pictures: {name}", ""]
        for p in pngs:
            dst = os.path.join(figs, name, os.path.basename(p))
            shutil.copyfile(p, dst)
            md.append(f"![{os.path.basename(p)}](figures/{name}/{os.path.basename(p)})")
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md[:12 + len(rows)]))
    print(f"\nreport -> {os.path.join(out, 'report.md')} | figures -> {figs}")


if __name__ == "__main__":
    main()
