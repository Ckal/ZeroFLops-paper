"""
ab.py - run a list of A/B experiments by itself, overnight, and keep score.

Like search.py, but for ideas instead of settings: you write the experiments
into a small text file, ab.py trains each one the same short way, compares it
with the base runs, and re-runs anything that looks like a win with a second
seed before calling it a win. Safe to stop and start again: finished runs are
never repeated.

  python ab.py experiments.txt                 run everything not done yet
  python ab.py experiments.txt --report        only rebuild the table

The experiment file (lines starting with # are comments):

  @common --data data/enwik8.train --val_file data/enwik8.valid --d 512 ...
  @tables wide  --words --fine_classes --sub_source wide --cache
  base     | tab  |
  short10  | tab  | --ctx_warmup 64,128,256 --ctx_warmup_frac 0.1
  wide     | wide |

  @common   the training options every experiment shares
  @tables   NAME OPTIONS: tables built once with --mode hard (runs/ab_NAME_hard.pt);
            "tab" means the tables you already have (runs/p_e8_tab_hard.pt, see --tab)
  NAME | TABLES | OPTIONS   one experiment: which tables, and what differs

"base" is run with two seeds; their difference is the chance wobble. An
experiment counts as better only if its mean beats the base mean by more than
twice the wobble (at least 0.002), with two seeds. Results: ab/results.md.
"""
import argparse, csv, os, re, shlex, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BEST = re.compile(r"best val BPC ([0-9.]+) at step (\d+)")
FIRST = re.compile(r"final: .*first letters of words ([0-9.]+)")


def parse(path):
    common, tables, exps = [], {}, []
    for raw in open(path, encoding="utf-8"):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@common"):
            common += shlex.split(line[len("@common"):], posix=False)
        elif line.startswith("@tables"):
            name, *opts = shlex.split(line[len("@tables"):], posix=False)
            tables[name] = opts
        else:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 2:
                raise SystemExit(f"cannot read line: {line}")
            exps.append((parts[0], parts[1], shlex.split(parts[2], posix=False) if len(parts) > 2 else []))
    return common, tables, exps


def data_opts(common):
    """--data / --val_file / --max_bytes / --val_data from the common options, for building tables."""
    out, it = [], iter(range(len(common)))
    for i in it:
        if common[i] in ("--data", "--val_file", "--val_data", "--max_bytes", "--test_mb") and i + 1 < len(common):
            out += [common[i], common[i + 1]]
    return out


def run(cmd, log_path):
    print("   " + " ".join(cmd[1:]), flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                             cwd=HERE)
        for line in p.stdout:
            lf.write(line)
            if line.startswith(("step", "best val", "final")) and ("000 |" in line or not line.startswith("step")):
                print("     " + line.rstrip()[:110], flush=True)
        p.wait()
    return p.returncode, (time.time() - t0) / 60


def load(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["name"], int(r["seed"])): r for r in csv.DictReader(f)}


def save(path, rows):
    keys = ["name", "seed", "tables", "options", "best_val", "best_step", "minutes", "first_letters"]
    with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows.values():
            w.writerow({k: r.get(k, "") for k in keys})
    os.replace(path + ".tmp", path)


def report(folder, exps, rows):
    base = [float(r["best_val"]) for (n, _), r in rows.items() if n == "base" and r["best_val"]]
    lines = ["# A/B results", "", f"Updated {time.strftime('%Y-%m-%d %H:%M')}. Best validation bits per byte, "
             "lower is better. Each run: the same short training.", ""]
    if len(base) >= 2:
        bm, wob = sum(base) / len(base), max(base) - min(base)
        thr = max(0.002, 2 * wob)
        lines += [f"- base: {', '.join(f'{v:.4f}' for v in base)} (mean {bm:.4f}, chance wobble {wob:.4f})",
                  f"- counts as better: a mean of two seeds below {bm - thr:.4f}", ""]
    else:
        bm, thr = None, None
    fl = lambda name: [float(r["first_letters"]) for (n, _), r in sorted(rows.items())
                       if n == name and r.get("first_letters")]
    fb = fl("base")
    fbm = sum(fb) / len(fb) if fb else None
    lines += ["| experiment | tables | what differs | seeds | best val | mean | vs base | verdict | first letters (vs base) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, tab, opts in exps:
        vals = [float(r["best_val"]) for (n, _), r in sorted(rows.items()) if n == name and r["best_val"]]
        if not vals:
            lines.append(f"| {name} | {tab} | {' '.join(opts)} | 0 | | | | not run | |")
            continue
        m = sum(vals) / len(vals)
        d = "" if bm is None else f"{m - bm:+.4f}"
        if name == "base" or bm is None:
            verdict = ""
        elif m < bm - thr and len(vals) >= 2:
            verdict = "**better**"
        elif m < bm - thr:
            verdict = "looks better: second seed pending"
        elif m > bm + thr:
            verdict = "worse"
        else:
            verdict = "no difference"
        f_ = fl(name)
        fcell = "" if not f_ else f"{sum(f_) / len(f_):.3f}" + \
            ("" if fbm is None or name == "base" else f" ({sum(f_) / len(f_) - fbm:+.3f})")
        lines.append(f"| {name} | {tab} | {' '.join(opts)} | {len(vals)} | "
                     f"{' / '.join(f'{v:.4f}' for v in vals)} | {m:.4f} | {d} | {verdict} | {fcell} |")
    with open(os.path.join(folder, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return bm, thr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--tab", default="runs/p_e8_tab_hard.pt", help="the tables called 'tab'")
    ap.add_argument("--folder", default="ab")
    ap.add_argument("--hours", type=float, default=0, help="stop starting new runs after this")
    ap.add_argument("--prefix", default="ab", help="name of the run files (runs/PREFIX_NAME_sSEED_best.pt); "
                    "use another one for a second experiment file so its 'base' does not overwrite the first")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    os.chdir(HERE)
    folder = args.folder
    os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
    common, tables, exps = parse(args.experiments)
    if not any(n == "base" for n, _, _ in exps):
        raise SystemExit("the experiment file needs a line called 'base'")
    res_path = os.path.join(folder, "results.csv")
    rows = load(res_path)
    if args.report:
        report(folder, exps, rows)
        return
    trainer = os.path.join(HERE, "hard_residual_lm.py")
    t_end = time.time() + args.hours * 3600 if args.hours else None

    def tables_path(tab):
        if tab == "tab":
            return args.tab
        if tab in ("", "none", "-"):
            return ""
        path = os.path.join("runs", f"ab_{tab}_hard.pt")
        if not os.path.exists(path):
            if tab not in tables:
                raise SystemExit(f"tables '{tab}' unknown: add a line '@tables {tab} OPTIONS'")
            print(f"\n== building tables '{tab}'", flush=True)
            cmd = [sys.executable, trainer, "--mode", "hard"] + data_opts(common) + tables[tab] + \
                  ["--sample", "0", "--out", "runs", "--tag", f"ab_{tab}"]
            code, _ = run(cmd, os.path.join(folder, "logs", f"tables_{tab}.log"))
            if code or not os.path.exists(path):
                raise SystemExit(f"building tables '{tab}' failed: see {folder}/logs/tables_{tab}.log")
        return path

    def one(name, tab, opts, seed):
        if (name, seed) in rows:
            return
        if t_end and time.time() > t_end:
            raise SystemExit("time is up")
        tag = f"{args.prefix}_{name}_s{seed}"
        hp = tables_path(tab)
        cmd = [sys.executable, trainer] + common + (["--load_hard", hp] if hp else []) + opts + \
              ["--seed", str(seed), "--tag", tag, "--out", "runs"]
        print(f"\n== {name}, seed {seed}  ({time.strftime('%H:%M')})", flush=True)
        code, mins = run(cmd, os.path.join(folder, "logs", f"{tag}.log"))
        text = open(os.path.join(folder, "logs", f"{tag}.log"), encoding="utf-8", errors="replace").read()
        m = BEST.findall(text)
        fm = FIRST.findall(text)
        rows[(name, seed)] = dict(name=name, seed=seed, tables=tab, options=" ".join(opts),
                                  best_val=m[-1][0] if m else "", best_step=m[-1][1] if m else "",
                                  minutes=f"{mins:.0f}", first_letters=fm[-1] if fm else "")
        if not m:
            print(f"   failed (see {folder}/logs/{tag}.log)")
        last = os.path.join("runs", f"{tag}_last.pt")
        if os.path.exists(last):
            os.remove(last)                       # keep the disk free; the best model stays
        save(res_path, rows)

    for seed in (0, 1):                           # the chance wobble first
        one("base", *[e for e in exps if e[0] == "base"][0][1:], seed)
    for name, tab, opts in exps:
        if name != "base":
            one(name, tab, opts, 0)
            bm, thr = report(folder, exps, rows)
            v = rows.get((name, 0), {}).get("best_val")
            if v and bm is not None and float(v) < bm - thr / 2:     # promising: confirm with a second seed
                one(name, tab, opts, 1)
    report(folder, exps, rows)


if __name__ == "__main__":
    main()
