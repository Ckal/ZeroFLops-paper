"""
twohop.py - text that only the memory can solve, and a two-hop question.

A made-up world: people live in cities, cities lie in countries. Every fact is
written ONLY into the memory (a small library of pages). The transformer trains
on dossiers about some people (group A) and is tested on people it has never
read about (group B). Without the memory, B cannot be answered at all.

  memory.txt   one page per city ("Quellar is a city in Mavoria. People who live
               in Quellar: Zorbin, Kelda, ...") and one per person ("Zorbin lives
               in Quellar.") - the tables and the related-articles library
  train.txt    dossiers about group A: some filler about the person, then ONE
               question sentence
  valid.txt    dossiers about group B1 (for choosing during training)
  test.txt     dossiers about group B2 + test.json (where the answers are)

Question kinds (the answer is in [brackets]):
  h1   "Zorbin lives in [Quellar]."          one hop: the tables know "Zorbin lives in"
  h2   "Zorbin lives in a city in [Mavoria]." two hops: person -> city -> country.
       No table context leads there. The related-articles memory can find
       Zorbin's pages by his name and copy the country from his city's page -
       if the transformer learns to combine them.
  h2b  "Zorbin lives in Quellar, a city in [Mavoria]."  two hops with the bridge
       (the city) written in the text

  python twohop.py make                      -> data/twohop/ + twohop.txt (the A/B runs)
  python ab.py twohop.txt --folder ab_twohop --prefix th
  python twohop.py score --feat runs/th_alone_s0_best.pt runs/th_base_s0_best.pt runs/th_related_s0_best.pt runs/th_related4_s0_best.pt

The score is per question kind: bits per byte on the answer, share of answers
fully right (every byte the model's first choice), first letter right.
Honest limit: hop 1 is done by the retrieval (by the name), hop 2 by copying. A
transformer that carries the city in its workspace and ASKS the memory with it
would be the next step (memory addressed by the workspace).
"""
import argparse, json, math, os, random, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SYL_C = "b c d f g h j k l m n p r s t v z br dr kr pl st tr sh th".split()
SYL_V = "a e i o u ai ei ou ia".split()
NOUNS = ("river garden market harbour tower library bridge forest valley museum festival school farm "
         "mountain island railway theatre castle village lake factory temple meadow orchard").split()
ADJS = "old quiet busy famous small large ancient bright distant hidden northern southern".split()
VERBS = "visited painted described photographed admired mentioned studied explored".split()


def names(rng, n, used):
    out = []
    while len(out) < n:
        w = "".join(rng.choice(SYL_C) + rng.choice(SYL_V) for _ in range(rng.choice((2, 2, 3))))
        w = w.capitalize()
        if w not in used and len(w) >= 4:
            used.add(w)
            out.append(w)
    return out


def page(title, text):
    return f"<page>\n  <title>{title}</title>\n  <text>{text}</text>\n</page>\n"


def filler(rng, p, n_bytes):
    out = []
    while sum(len(s) + 1 for s in out) < n_bytes:
        k = rng.randrange(4)
        if k == 0:
            s = f"{p} {rng.choice(VERBS)} the {rng.choice(ADJS)} {rng.choice(NOUNS)}."
        elif k == 1:
            s = f"In {rng.randrange(1900, 2021)}, {p} wrote about a {rng.choice(NOUNS)}."
        elif k == 2:
            s = f"Friends say {p} likes the {rng.choice(ADJS)} {rng.choice(NOUNS)} best."
        else:
            s = f"{p} has {rng.randrange(2, 99)} books about the {rng.choice(NOUNS)}."
        out.append(s)
    return " ".join(out)


def make(args):
    rng = random.Random(args.seed)
    used = set(w.capitalize() for w in NOUNS + ADJS + VERBS)
    countries = names(rng, args.countries, used)
    cities = names(rng, args.cities, used)
    people = names(rng, args.people, used)
    country_of = {c: rng.choice(countries) for c in cities}
    city_of = {p: rng.choice(cities) for p in people}
    residents = {c: [] for c in cities}
    for p in people:
        residents[city_of[p]].append(p)
    pages = [page(c, f"{c} is a city in {country_of[c]}. People who live in {c}: {', '.join(residents[c])}.")
             for c in cities]
    pages += [page(p, f"{p} is a person. {p} lives in {city_of[p]}.") for p in people]
    rng.shuffle(pages)
    os.makedirs(args.out, exist_ok=True)
    mem = "".join(pages)
    open(os.path.join(args.out, "memory.txt"), "w", encoding="utf-8", newline="\n").write(mem)

    rng.shuffle(people)
    nA = int(len(people) * 0.8)
    nV = int(len(people) * 0.05)
    groups = {"train": people[:nA], "valid": people[nA:nA + nV], "test": people[nA + nV:]}

    def dossier(p, kind):
        c, k = city_of[p], country_of[city_of[p]]
        head = filler(rng, p, args.filler)
        if kind == "h1":
            q, ans = f"{p} lives in ", c
        elif kind == "h2":
            q, ans = f"{p} lives in a city in ", k
        else:
            q, ans = f"{p} lives in {c}, a city in ", k
        pre = f"<page>\n  <title>{p}</title>\n  <text>{head} {q}"
        return pre, ans, f".</text>\n</page>\n"

    meta = {}
    for g, ps in groups.items():
        parts, spans, pos = [], [], 0
        for p in ps:
            for kind in ("h1", "h2", "h2b"):
                pre, ans, post = dossier(p, kind)
                spans.append(dict(kind=kind, person=p, start=pos + len(pre), answer=ans))
                d = pre + ans + post
                parts.append((d, spans[-1]))
                pos += len(d)
        if True:                                         # shuffle the dossiers (no neighbours to copy from)
            rng.shuffle(parts)
        text, pos, sp = [], 0, []
        for d, s in parts:
            s = dict(s)
            s["start"] = pos + d.index(s["answer"] + ".</text>")
            text.append(d)
            sp.append(s)
            pos += len(d)
        open(os.path.join(args.out, f"{g}.txt"), "w", encoding="utf-8", newline="\n").write("".join(text))
        meta[g] = sp
    json.dump(meta["test"], open(os.path.join(args.out, "test.json"), "w"))
    json.dump(meta["valid"], open(os.path.join(args.out, "valid.json"), "w"))

    sys.path.insert(0, HERE)
    import hard_residual_lm as tr
    lib_path = os.path.join(args.out, "memory_lib.pt")
    tr.Library.from_text(np.frombuffer(mem.encode(), dtype=np.uint8).copy()).save(lib_path)

    d = args.out.replace("\\", "/")
    common = (f"@common --data {d}/train.txt --val_file {d}/valid.txt --foreign_tables 1 --lib_path {d}/memory_lib.pt "
              f"--d 256 --layers 4 --heads 4 --ctx 256 --batch 32 --steps {args.steps} --lr 0.002 --warmup 500 "
              f"--dropout 0.1 --rope --arch modern --eval_every 1000 --patience 0 --sample 0 --mtp 2 --ema 0.999 "
              f"--wd_skip_1d 1 --final_eval_windows 256")
    mem_opts = ("--hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 "
                "--inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 64")
    lines = ["# twohop.py: facts only in the memory. Score with:",
             "#   python twohop.py score --feat runs/th_alone_s0_best.pt runs/th_base_s0_best.pt "
             "runs/th_related_s0_best.pt runs/th_related4_s0_best.pt",
             "# ('base' = the tables only; ab.py compares every line with it)",
             common, "",
             f"@tables thmem --data {d}/memory.txt --val_file {d}/valid.txt --words --fine_classes --cache --order 6 --long_min 1",
             "",
             "# no memory: group B cannot be known",
             "alone    | -     | ",
             "# the tables only: 'Zorbin lives in' -> the city (one hop); the country has no table context",
             f"base     | thmem | {mem_opts}",
             "# + related articles: Zorbin's own page and his city's page can be found by his name",
             f"related  | thmem | {mem_opts} --related 2 --related_bytes 1024",
             f"related4 | thmem | {mem_opts} --related 4 --related_bytes 1024"]
    open(os.path.join(HERE, "twohop.txt"), "w").write("\n".join(lines) + "\n")
    print(f"world: {len(countries)} countries, {len(cities)} cities, {len(people):,} people")
    for g in groups:
        print(f"  {g}.txt: {len(groups[g]):,} people, {os.path.getsize(os.path.join(args.out, g + '.txt')) / 1e6:.1f} MB")
    print(f"  memory.txt: {len(mem) / 1e6:.2f} MB, library {lib_path}")
    print("runs -> twohop.txt:  python ab.py twohop.txt --folder ab_twohop --prefix th")


def score(args):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, HERE)
    import analyze as A
    tr = A.TR = A.load_trainer(os.path.join(HERE, "hard_residual_lm.py"))
    text = np.fromfile(os.path.join(args.data, "test.txt"), dtype=np.uint8)
    spans = json.load(open(os.path.join(args.data, "test.json")))
    rng = random.Random(0)
    by = {}
    for s in spans:
        by.setdefault(s["kind"], []).append(s)
    pick = [s for k in sorted(by) for s in rng.sample(by[k], min(args.n, len(by[k])))]
    text_t = torch.from_numpy(text)
    rows = []
    for path in args.feat:
        model, hm, info = A.load_model(tr, path, "", args.device)
        if hm is not None and args.lib_path:
            hm.attach_lib(args.lib_path)
        H = hm.hist if hm is not None else 1
        T = info["ctx"]
        wf_all = torch.from_numpy(tr.word_features(text, hm.cls_of)[0]) if (hm is not None and hm.word_tabs) else None
        res = {k: [0.0, 0, 0, 0, 0] for k in by}          # bits, bytes, answers fully right, first letter right, n
        for i in range(0, len(pick), args.batch):
            sp = pick[i:i + args.batch]
            a = [s["start"] for s in sp]                     # first answer byte
            ws = [x - T // 2 - 1 for x in a]                 # x window start: the answer sits at y index T//2
            st = [w - H for w in ws]
            buf = tr.gather(text_t, st, H + T + 1).to(args.device).long()
            x, y, fin = tr.split(buf, H)
            hard = None
            if hm is not None:
                wf = tr.gather(wf_all, st, *hm.wf_span(T)).to(args.device) if wf_all is not None else None
                with torch.no_grad():
                    hard = hm.query(fin, wf, pad=tr.pad_of(st, args.device))
            with torch.no_grad():
                lg = model(x, hard).float()
            lp = F.log_softmax(lg, -1)
            for j, s in enumerate(sp):
                n = len(s["answer"])
                yy = y[j, T // 2:T // 2 + n]
                ll = lp[j, T // 2:T // 2 + n].gather(-1, yy[:, None]).squeeze(-1)
                top = lg[j, T // 2:T // 2 + n].argmax(-1)
                r = res[s["kind"]]
                r[0] += float(-ll.sum()) / math.log(2)
                r[1] += n
                r[2] += int(bool((top == yy).all()))
                r[3] += int(bool(top[0] == yy[0]))
                r[4] += 1
        rows.append((os.path.basename(path), res))
        del model, hm
    print(f"\ntwohop test: {args.n} questions per kind, people the transformer never read about\n")
    print(f"{'model':>28s} " + " ".join(f"{k + ' bits/byte':>13s} {k + ' right':>9s} {k + ' 1st':>7s}" for k in sorted(by)))
    for name, res in rows:
        print(f"{name[-28:]:>28s} " + " ".join(
            f"{res[k][0] / max(1, res[k][1]):13.3f} {100 * res[k][2] / max(1, res[k][4]):8.1f}% "
            f"{100 * res[k][3] / max(1, res[k][4]):6.1f}%" for k in sorted(by)))
    print("\nright = every byte of the answer was the model's first choice; 1st = the first letter was.")
    print(f"Chance for a country: about {100 / max(1, len(set(s['answer'] for s in by.get('h2', [])))):.1f}% "
          f"(1 of the countries seen here).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", default="data/twohop")
    m.add_argument("--people", type=int, default=12000)
    m.add_argument("--cities", type=int, default=600)
    m.add_argument("--countries", type=int, default=60)
    m.add_argument("--filler", type=int, default=400, help="bytes about the person before the question")
    m.add_argument("--steps", type=int, default=8000)
    m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--feat", nargs="+", required=True)
    s.add_argument("--data", default="data/twohop")
    s.add_argument("--lib_path", default="")
    s.add_argument("--n", type=int, default=600, help="questions per kind")
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    args = ap.parse_args()
    make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    main()
