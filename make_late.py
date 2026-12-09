"""
make_late.py - A/B tests that start LATE: from a snapshot of a long run.

Some ideas only pay once a model has trained long (the memory's share of the workspace
doubled only between 400k and 800k steps in gold). A 20k-step test from scratch cannot
see that. This writes an ab.py list whose every line starts from the same snapshot,
trains a short stretch more, and differs only in the idea being tested. New inputs and
heads start at zero / fresh, so step 0 of every line is the snapshot itself.

It is a screen, not a proof: a winner here still needs a long run from scratch.

  python make_late.py --from runs\\gold_step400000.pt
  python ab.py late.txt --folder ab_late --prefix late
"""
import argparse, os, re

import torch

HERE = os.path.dirname(os.path.abspath(__file__))

SKIP = {"tag", "out", "seed", "steps", "init", "resume", "self_teacher", "self_alpha", "snapshot_every",
        "ctx_warmup", "ctx_warmup_frac", "trackio", "lr", "warmup", "eval_every", "patience",
        "final_eval_windows", "ckpt", "test_file", "save_every", "sample", "device"}
LINES = [
    ("base", ""),
    ("intent", "--intent 0.1"),
    ("intent_feed", "--intent 0.1 --intent_feed 1"),
    ("doubt", "--senses 2"),
    ("stack", "--stack 1"),
    ("age", "--age 4,8"),
    ("related_age", "--related 2 --age 4,8"),
    ("lie2", "--mem_lie 0.02"),
]


def to_cli(args):
    src = open(os.path.join(HERE, "hard_residual_lm.py"), encoding="utf-8").read()
    known = set(re.findall(r'add_argument\("--([A-Za-z0-9_]+)"', src))       # options the trainer has today
    out = []
    for k, v in sorted(args.items()):
        if k in SKIP or v is None or k not in known or (k == "mode" and v == "eval"):
            continue
        if isinstance(v, bool):
            if v:
                out.append(f"--{k}")
            continue
        if isinstance(v, str):
            if v == "":
                continue
            v = v.replace("\\", "/")
            if " " in v:
                continue
        if isinstance(v, (list, tuple)):
            continue
        out += [f"--{k}", str(v)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, help="the snapshot to start every line from")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=0.00045,
                    help="start learning rate (gold's cosine schedule is at about half its peak at 400k)")
    ap.add_argument("--out", default="late.txt")
    a = ap.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    args = dict(ck.get("args") or {})
    if not args:
        raise SystemExit(f"{a.src} carries no training settings")
    if ck.get("hard_path") and not args.get("load_hard"):
        args["load_hard"] = ck["hard_path"]
    common = to_cli(args) + ["--init", a.src.replace("\\", "/"), "--steps", str(a.steps), "--lr", str(a.lr),
                             "--warmup", "500", "--eval_every", "2000", "--patience", "0", "--sample", "0",
                             "--final_eval_windows", "512"]
    lines = [f"# Late A/B: every line starts from {a.src} (step {ck.get('step')}) and trains {a.steps:,} steps more.",
             "# A screen for ideas that only pay late - a winner still needs a long run from scratch.",
             "#", f"#   python ab.py {a.out} --folder ab_late --prefix late", "#",
             "@common " + " ".join(common), ""]
    lines += [f"{n:<12s} | - | {o}" for n, o in LINES]
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{a.out}: {len(LINES)} lines from {a.src} (step {ck.get('step')}), {a.steps:,} steps each")
    print(f"  python ab.py {a.out} --folder ab_late --prefix late")


if __name__ == "__main__":
    main()
