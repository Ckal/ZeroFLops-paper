"""
knowledge_test.py - does the knowledge live in the TABLE or in the WEIGHTS?

The transformer stays frozen (no training at all). Only its counted memory is
rebuilt from different text, and the same model is scored again. Each test
needs one table build (minutes) and one evaluation (minutes).

  python knowledge_test.py --ckpt runs\\silver_best.pt
  python knowledge_test.py --ckpt runs\\silver_best.pt --extra_file data\\enwik9 --extra_skip 101000000

Tests (all on the frozen model):

  1 test text, original tables            the normal score (new text for both)
  2 slice S of the TRAINING text,         S is in the tables and was seen by the weights
    original tables
  3 slice S, tables built WITHOUT S       S is only in the weights: "deleted" from memory.
                                          If 3 is close to 1, deleting the counts deletes
                                          the knowledge; if 3 is much lower than 1, the
                                          weights learned S by heart
  4 test, tables from only 5 MB           how much memory size matters
  5 test, tables from only 30 MB          (with test 1 and 6: a curve of score against
                                          memory size, without retraining)
  6 test, tables from training text +     MORE knowledge, never seen by the weights
    extra text (--extra_file)
  7 test, tables from extra text only     a completely different memory of the same size
    (same size as the training text)

Tests 6 and 7 need --extra_file: other text of the same kind, e.g. enwik9
(enwik8 is its first 100 MB; --extra_skip 101000000 starts 1 MB after the
enwik8 test text, so no article runs across). They use text outside enwik8:
a separate experiment, not an enwik8 benchmark result.

Files go to data/knowledge/ and runs/knowledge/ (tables, shared by all models with the
same tables) and runs/knowledge/<model>/ (its scores); finished steps are skipped
when you start it again. Results: runs/knowledge/<model>/results*.md.
"""
import argparse, json, os, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MB = 1_000_000


def run(cmd, log):
    print("   " + " ".join(cmd[1:])[:160], flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=HERE)
    if p.returncode:
        raise SystemExit(f"failed - see {log}")
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="the frozen model")
    ap.add_argument("--train", default="data/enwik8.train")
    ap.add_argument("--val", default="data/enwik8.valid")
    ap.add_argument("--test", default="data/enwik8.test")
    ap.add_argument("--table_opts", default="--words --fine_classes --sub_source wide --cache --order 6",
                    help="the options the model's tables were built with (default: the word6 tables of "
                         "silver and gold)")
    ap.add_argument("--classes_from", default="", help="default: the model's own tables (same word classes)")
    ap.add_argument("--slice_at", type=float, default=40, help="slice S starts here in the training text (MB)")
    ap.add_argument("--slice_mb", type=float, default=5)
    ap.add_argument("--small", default="5,30", help="small memory sizes in MB (tests 4, 5)")
    ap.add_argument("--extra_file", default="", help="more text of the same kind (tests 6, 7)")
    ap.add_argument("--extra_skip", type=int, default=0, help="bytes of --extra_file to skip first")
    ap.add_argument("--extra_mb", type=float, default=0, help="test 6: MB of extra text (default: as much "
                                                               "as the training text)")
    ap.add_argument("--domain_file", default="",
                    help="text of ANOTHER kind (web text, books, code): tests 8-10 teach the frozen model "
                         "this domain by counting only")
    ap.add_argument("--domain_test_mb", type=float, default=2, help="held-out end of --domain_file that is scored")
    ap.add_argument("--trainer", default=os.path.join(HERE, "hard_residual_lm.py"))
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    os.chdir(HERE)
    ddir, rdir = os.path.join("data", "knowledge"), os.path.join("runs", "knowledge")
    os.makedirs(ddir, exist_ok=True)
    os.makedirs(rdir, exist_ok=True)

    import torch
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    orig = ck.get("hard_path") and os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), ck["hard_path"])
    if not orig or not os.path.exists(orig):
        raise SystemExit(f"cannot find the model's tables ({orig})")
    classes = args.classes_from or orig
    del ck
    print(f"frozen model {args.ckpt} | its tables {orig}")

    train = np.memmap(args.train, dtype=np.uint8, mode="r")
    files = {}

    def write(name, parts):
        path = os.path.join(ddir, name)
        if not os.path.exists(path):
            with open(path + ".tmp", "wb") as f:
                for p in parts:
                    f.write(np.asarray(p).tobytes())
            os.replace(path + ".tmp", path)
        files[name] = path
        return path

    a, b = int(args.slice_at * MB), int((args.slice_at + args.slice_mb) * MB)
    sk = f"{args.slice_at:g}_{args.slice_mb:g}"                 # file names carry the settings
    write(f"slice{sk}.txt", [train[a:b]])
    write(f"minus{sk}.txt", [train[:a], train[b:]])
    smalls = [float(x) for x in args.small.split(",") if x.strip()]
    for s in smalls:
        write(f"small{s:g}.txt", [train[:int(s * MB)]])
    if args.extra_file:
        extra = np.memmap(args.extra_file, dtype=np.uint8, mode="r")[args.extra_skip:]
        n_plus = int(args.extra_mb * MB) if args.extra_mb else len(train)
        if len(extra) < max(n_plus, len(train)):
            raise SystemExit(f"--extra_file has only {len(extra) / MB:.0f} MB after --extra_skip")
        pk = f"{n_plus / MB:g}_{args.extra_skip}"
        write(f"plus{pk}.txt", [train, extra[:n_plus]])
        write(f"only{args.extra_skip}.txt", [extra[:len(train)]])

    if args.domain_file:                                      # tests 8-10: another kind of text
        dom = np.memmap(args.domain_file, dtype=np.uint8, mode="r")
        dname = os.path.splitext(os.path.basename(args.domain_file))[0]
        n_test = int(args.domain_test_mb * MB)
        n_mem = min(len(dom) - n_test, len(train))
        if n_mem < MB:
            raise SystemExit(f"--domain_file is too small ({len(dom) / MB:.1f} MB)")
        write(f"dom_{dname}_test.txt", [dom[len(dom) - n_test:]])       # scored, never in any memory
        write(f"dom_{dname}_mem.txt", [dom[:n_mem]])
        write(f"dom_{dname}_plus.txt", [train, dom[:n_mem]])

    def tables(tag, text):
        path = os.path.join(rdir, f"k_{tag}_hard.pt")
        if not os.path.exists(path):
            print(f"\n== building tables '{tag}' from {text}")
            cmd = [sys.executable, args.trainer, "--mode", "hard", "--data", text, "--val_file", args.val,
                   "--classes_from", classes] + args.table_opts.split() + \
                  ["--sample", "0", "--out", rdir, "--tag", f"k_{tag}"]
            s = run(cmd, os.path.join(rdir, f"build_{tag}.log"))
            print(f"   done in {s / 60:.1f} min")
        return path

    stem = os.path.splitext(os.path.basename(args.ckpt))[0]
    edir = os.path.join(rdir, stem)                        # scores belong to one model
    os.makedirs(edir, exist_ok=True)

    def score(name, hard, text, extra=()):
        js = os.path.join(edir, f"{name}_eval.json")
        old = os.path.join(rdir, f"{name}_eval.json")          # first version: silver's scores lay here
        if not os.path.exists(js) and stem == "silver_best" and os.path.exists(old):
            js = old
        if not os.path.exists(js):
            print(f"\n== scoring '{name}': {text} with {hard}")
            cmd = [sys.executable, args.trainer, "--mode", "eval", "--ckpt", args.ckpt, "--load_hard", hard,
                   "--val_file", args.val, "--test_file", text, "--slide_eval", "--tag", name, "--out", edir] + list(extra)
            run(cmd, os.path.join(edir, f"eval_{name}.log"))
        with open(js) as f:
            e = json.load(f)
        print(f"   {name}: {e['bpc']:.4f} bits per byte")
        return e

    res = {}
    res["1"] = score("t1_test_orig", orig, args.test)
    if sk == "40_5":                                            # names of the first version
        n2, n3, tm = "t2_slice_orig", "t3_slice_minus", "minus"
    else:
        n2, n3, tm = f"t2_slice{sk}_orig", f"t3_slice{sk}_minus", f"minus{sk}"
    res["2"] = score(n2, orig, files[f"slice{sk}.txt"])
    res["2b"] = score(n2 + "_loo", orig, files[f"slice{sk}.txt"], ["--loo_eval"])   # own count left out
    res["3"] = score(n3, tables(tm, files[f"minus{sk}.txt"]), files[f"slice{sk}.txt"])
    for i, s in enumerate(smalls):
        res[f"s{s:g}"] = score(f"t{4 + i}_test_small{s:g}", tables(f"small{s:g}", files[f"small{s:g}.txt"]),
                               args.test)
    if args.extra_file:
        first = pk == f"{len(train) / MB:g}_101000000"            # names of the first version
        res["6"] = score("t6_test_plus" if first else f"t6_test_plus{pk}",
                         tables("plus" if first else f"plus{pk}", files[f"plus{pk}.txt"]), args.test)
        oname = "only" if args.extra_skip == 101000000 else f"only{args.extra_skip}"
        res["7"] = score("t7_test_only" if oname == "only" else f"t7_test_{oname}",
                         tables(oname, files[f"only{args.extra_skip}.txt"]), args.test)

    if args.domain_file:
        dt = files[f"dom_{dname}_test.txt"]
        res["8"] = score(f"t8_{dname}_orig", orig, dt)
        res["9"] = score(f"t9_{dname}_dom", tables(f"dom_{dname}", files[f"dom_{dname}_mem.txt"]), dt)
        res["10"] = score(f"t10_{dname}_plus", tables(f"domplus_{dname}", files[f"dom_{dname}_plus.txt"]), dt)

    f = lambda k: f"{res[k]['bpc']:.4f}" if k in res else "not run"
    lines = ["# Knowledge test: table or weights?", "",
             f"Frozen model {args.ckpt}; only the counted memory changes. Bits per byte, every byte scored.", "",
             "| # | text scored | memory built from | bits per byte |", "|---|---|---|---|",
             f"| 1 | test (new) | training text (as trained) | {f('1')} |",
             f"| 2 | slice S of the training text | training text, S included | {f('2')} |",
             f"| 2b | slice S, each byte's own count left out | training text, S included | {f('2b')} |",
             f"| 3 | slice S | training text WITHOUT S | {f('3')} |"]
    for i, s in enumerate(smalls):
        lines.append(f"| {4 + i} | test | first {s:g} MB of the training text | {f(f's{s:g}')} |")
    lines += [f"| 6 | test | training text + {(int(args.extra_mb * MB) if args.extra_mb else len(train)) / MB:.0f} MB "
              f"extra text | {f('6')} |",
              f"| 7 | test | extra text only (no enwik8) | {f('7')} |", ""]
    if "3" in res:
        d_mem = res["3"]["bpc"] - res["2b"]["bpc"]
        d_new = res["1"]["bpc"] - res["3"]["bpc"]
        lines += ["How to read it:", "",
                  f"- Deleting S from the memory costs {d_mem:+.4f} bits per byte on S (3 minus 2b): "
                  "what the TABLE knew about S. Row 2 is lower than 2b because there each byte also "
                  "finds its own count: that part is self-recall, not knowledge.",
                  (f"- Of S's whole advantage over new text ({res['1']['bpc'] - res['2b']['bpc']:.4f}), the "
                   f"table holds {100 * d_mem / (res['1']['bpc'] - res['2b']['bpc']):.0f}%: "
                   "the share that deleting the counts removes."
                   if res['1']['bpc'] - res['2b']['bpc'] > 0.005 and res['3']['bpc'] < res['1']['bpc'] else
                   "- After deleting, S is no easier than new text: the table held all of S's advantage "
                   "(the weights never learned S, or S is a harder piece of text)."
                   if res['3']['bpc'] >= res['1']['bpc'] else
                   "- S is not easier than new text even with the table: no share to compute."),
                  f"- After deleting, S scores {res['3']['bpc']:.4f} against {res['1']['bpc']:.4f} for new text: "
                  + (f"{d_new:.4f} easier, which is roughly what the WEIGHTS learned about S by heart."
                     if d_new > 0 else "no easier than new text, so deleting the counts deleted the knowledge.")
                  + " Caveat: two different 5 MB pieces of Wikipedia differ in difficulty by a few hundredths "
                  "anyway, so only a clear gap counts."]
    if "8" in res:
        lines += ["", f"Another kind of text ({args.domain_file}): the held-out last {args.domain_test_mb:g} MB "
                  "is scored, never in any memory.", "",
                  "| # | memory built from | bits per byte |", "|---|---|---|",
                  f"| 8 | enwik8 training text (as trained) | {f('8')} |",
                  f"| 9 | {n_mem / MB:.0f} MB of this kind of text only | {f('9')} |",
                  f"| 10 | enwik8 training text + that text | {f('10')} |", "",
                  f"- Teaching the frozen model a new kind of text by counting changes its score there by "
                  f"{res['10']['bpc'] - res['8']['bpc']:+.4f} (10 minus 8). Note: the word classes stay the "
                  "enwik8 ones, so words new to enwik8 all fall into one class."]
    if "6" in res:
        lines.append(f"- More memory without retraining changes the test score by {res['6']['bpc'] - res['1']['bpc']:+.4f} "
                     "(6 minus 1); a completely different memory by "
                     f"{res['7']['bpc'] - res['1']['bpc']:+.4f} (7 minus 1).")
    out = os.path.join(edir, "results.md" if sk == "40_5" and (not args.extra_file or first) and not args.domain_file
                       else f"results_slice{sk}" + (f"_plus{pk}" if args.extra_file else "")
                       + (f"_{dname}" if args.domain_file else "") + ".md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + f"\n\n-> {out}")


if __name__ == "__main__":
    main()
