"""
thinkworld.py - the reasoning benchmark: does the small model CHAIN facts, or take a shortcut?

Two worlds, both made up, so no fact can come from Wikipedia or from training by heart:

MEM (closed book) - the facts live ONLY in the counted memory (tables + library of pages).
  people work for companies, companies sit in cities, cities lie in countries.
  memory.txt          one page per person ("Zorbin works for Plenta."), per company ("Plenta
                      is a company in Darvel.") and per city ("Darvel is a city in Seltia.").
                      Pages do NOT list their members, so a page can only be found by its
                      own name: no shortcut through the person's name ("lexical closure").
  memory_closure.txt  the same world WITH member lists (the old two-hop design) - the
                      shortcut on purpose, to measure how much of a result is the shortcut.
  HELD-OUT CHAINS     a share of the cities (and all companies in them) never appear in any
                      training dossier. Test people from there ("unseen") can only be answered
                      by chaining through the memory - the weights never saw city -> country.
                      Test people from the other cities are "seen" (other people trained on them).
  Question kinds:     h1  "Company of Zorbin: [Plenta]."                    1 hop
                      h2  "City of Zorbin's company: [Darvel]."             2 hops
                      h2b the same, with "Zorbin works for Plenta." at the start of the dossier:
                          the bridge is handed over (an oracle for the first hop)
                      h3  "Country of Zorbin's company: [Seltia]."          3 hops
                      h3b the same, with "Zorbin works for Plenta, a company in Darvel." at the start
  memory_edit.txt     the SAME world, but half of the test people work somewhere else now.
                      test_edit.txt asks the edited people. Score a FROZEN model with the edited
                      memory: does its answer follow the memory (redirect) or the old fact?

BOOK (open book) - the facts are written into the text itself, with distractor chains, and
  every note has FRESH made-up names, so nothing can be learned by heart: only the operation.
  book_train.txt      questions h1-h4 (chains of 4 facts: person - company - city - country -
                      continent; 2 distractor chains; facts shuffled)
  book_test.txt       h1-h4 on notes with names never seen: the operation, not the facts
  book_small_train.txt  a SMALL fixed training set (few notes, repeated very often): the
                      grokking test. Learn it by heart first; does test accuracy jump late?

  python thinkworld.py make --out data/think2    -> data/think2/ + think2_mem.txt + think2_book.txt
  python ab.py think2_mem.txt  --folder ab_think2_mem  --prefix think2m
  python ab.py think2_book.txt --folder ab_think2_book --prefix think2b
  python thinkworld.py score --data data/think2 --feat runs/think2m_related_s0_best.pt          (mem test)
  python thinkworld.py score --data data/think2 --edit --feat runs/think2m_related_s0_best.pt   (redirect)
  python thinkworld.py score --data data/think2 --book --feat runs/think2b_base_s0_best.pt
  python thinkworld.py score --data data/think2 --book --feat "runs/think2b_grok_wd1_s0_step*.pt"  (curve)
Table, run and file names follow the folder name, so a new world never mixes with an old one.

Score per question kind (and per seen/unseen): share of answers fully right (every byte the
model's first choice), first letter right, bits per byte of the answer.
"""
import argparse, glob, json, math, os, random, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SYL_C = "b c d f g h j k l m n p r s t v z br dr kr pl st tr sh th".split()
SYL_V = "a e i o u ai ei ou ia".split()
WORDS = ("river garden market harbour tower library bridge forest valley museum festival school farm "
         "mountain island railway theatre castle village lake factory temple meadow orchard old quiet "
         "busy famous small large ancient bright distant hidden northern southern visited painted described "
         "photographed admired mentioned studied explored company city country person works question").split()
NOUNS = WORDS[:23]
ADJS = WORDS[23:35]
VERBS = WORDS[35:43]


def name_pool(rng, n, used, syl=(2, 2, 3)):
    out = []
    while len(out) < n:
        w = "".join(rng.choice(SYL_C) + rng.choice(SYL_V) for _ in range(rng.choice(syl))).capitalize()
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


# kind -> (bridge sentence at the START of the dossier, question right before the answer, answer).
# Every question names its kind BEFORE the answer ("Company of" / "City of" / "Country of"):
# version 1 asked "Zorbin works for " for h1 and "Zorbin works for a company in ..." for h2/h3,
# so at the answer the model could not know which question it was (it said "a ...").
# The bridge (h2b, h3b) stands at the start, so it lies BEFORE the window and the related-
# articles lookup can use it: the second lookup handed over (the "oracle" second hop).
QUESTIONS = {
    "h1": lambda p, c, y: ("", f"Company of {p}: ", "co"),
    "h2": lambda p, c, y: ("", f"City of {p}'s company: ", "city"),
    "h2b": lambda p, c, y: (f"{p} works for {c}.", f"City of {p}'s company: ", "city"),
    "h3": lambda p, c, y: ("", f"Country of {p}'s company: ", "country"),
    "h3b": lambda p, c, y: (f"{p} works for {c}, a company in {y}.", f"Country of {p}'s company: ", "country"),
}


def write_dossiers(path, items):
    """items: (person, kind, (bridge, question), answer, group, filler text) -> text file + spans."""
    parts, spans, pos = [], [], 0
    for p, kind, (bridge, q), ans, group, head in items:
        pre = f"<page>\n  <title>{p}</title>\n  <text>{(bridge + ' ') if bridge else ''}{head} {q}"
        d = pre + ans + ".</text>\n</page>\n"
        spans.append(dict(kind=kind, person=p, group=group, answer=ans, start=pos + len(pre)))
        parts.append(d)
        pos += len(d)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(parts))
    return spans


# ---------------------------------------------------------------- MEM world
def make_mem(args, rng, tr):
    used = set(w.capitalize() for w in WORDS)
    countries = name_pool(rng, args.countries, used)
    cities = name_pool(rng, args.cities, used)
    companies = name_pool(rng, args.companies, used)
    people = name_pool(rng, args.people, used)
    country_of = {y: rng.choice(countries) for y in cities}
    city_of = {c: rng.choice(cities) for c in companies}
    held_cities = set(rng.sample(cities, int(len(cities) * args.heldout)))
    held_cos = [c for c in companies if city_of[c] in held_cities]
    open_cos = [c for c in companies if city_of[c] not in held_cities]
    # people: unseen (company in a held-out city) only in valid/test; seen split normally
    rng.shuffle(people)
    n_unseen = int(len(people) * args.heldout)
    unseen_p, seen_p = people[:n_unseen], people[n_unseen:]
    co_of = {p: rng.choice(held_cos) for p in unseen_p}
    co_of.update({p: rng.choice(open_cos) for p in seen_p})
    nA, nV = int(len(seen_p) * 0.8), int(len(seen_p) * 0.05)
    groups = {"train": [(p, "seen") for p in seen_p[:nA]],
              "valid": [(p, "seen") for p in seen_p[nA:nA + nV]] + [(p, "unseen") for p in unseen_p[:len(unseen_p) // 5]],
              "test": [(p, "seen") for p in seen_p[nA + nV:]] + [(p, "unseen") for p in unseen_p[len(unseen_p) // 5:]]}

    def memory(co_of_, closure):
        members = {c: [] for c in companies}
        for p, c in co_of_.items():
            members[c].append(p)
        in_city = {y: [] for y in cities}
        for c in companies:
            in_city[city_of[c]].append(c)
        pg = [page(p, f"{p} is a person. {p} works for {c}.") for p, c in co_of_.items()]
        for c in companies:
            t = f"{c} is a company in {city_of[c]}."
            if closure and members[c]:
                t += f" People who work for {c}: {', '.join(members[c])}."
            pg.append(page(c, t))
        for y in cities:
            t = f"{y} is a city in {country_of[y]}."
            if closure and in_city[y]:
                t += f" Companies in {y}: {', '.join(in_city[y])}."
            pg.append(page(y, t))
        r = random.Random(args.seed + 7)
        r.shuffle(pg)
        return "".join(pg)

    def ask(p, kind, co_of_):
        c = co_of_[p]
        y = city_of[c]
        bridge, q, what = QUESTIONS[kind](p, c, y)
        return (bridge, q), {"co": c, "city": y, "country": country_of[y]}[what]

    out = args.out
    files = {}
    for name, co_map, closure in (("memory", co_of, False), ("memory_closure", co_of, True)):
        files[name] = memory(co_map, closure)
    meta = {}
    for g, ps in groups.items():
        items = []
        for p, grp in ps:
            for kind in QUESTIONS:
                q, ans = ask(p, kind, co_of)
                items.append((p, kind, q, ans, grp, filler(rng, p, args.filler)))
        rng.shuffle(items)                                  # no neighbours to copy from
        meta[g] = write_dossiers(os.path.join(out, f"{g}.txt"), items)
    # the edited memory: half of the test people work somewhere else (another country)
    test_people = [p for p, _ in groups["test"]]
    edited = set(rng.sample(test_people, len(test_people) // 2))
    co_edit = dict(co_of)
    for p in edited:
        old_country = country_of[city_of[co_of[p]]]
        pool = [c for c in companies if country_of[city_of[c]] != old_country]
        co_edit[p] = rng.choice(pool)
    files["memory_edit"] = memory(co_edit, False)
    grp_of = dict(groups["test"])
    items = []
    for p in sorted(edited):
        for kind in ("h1", "h2", "h3"):
            q, ans = ask(p, kind, co_edit)
            q0, ans0 = ask(p, kind, co_of)
            items.append((p, kind, q, ans, grp_of[p], filler(rng, p, args.filler)))
    sp = write_dossiers(os.path.join(out, "test_edit.txt"), items)
    for s in sp:                                            # the old answer, for "stuck" counting
        s["old"] = ask(s["person"], s["kind"], co_of)[1]
    meta["test_edit"] = sp
    meta["test_unchanged"] = [s for s in meta["test"] if s["person"] not in edited]
    for name, text in files.items():
        with open(os.path.join(out, f"{name}.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        tr.Library.from_text(np.frombuffer(text.encode(), dtype=np.uint8).copy()).save(
            os.path.join(out, f"{name}_lib.pt"))
    for k, v in meta.items():
        json.dump(v, open(os.path.join(out, f"{k}.json"), "w"))
    n_seen = sum(1 for _, g in groups["test"] if g == "seen")
    print(f"MEM world: {len(countries)} countries, {len(cities)} cities ({len(held_cities)} held out), "
          f"{len(companies)} companies, {len(people):,} people")
    print(f"  train {len(groups['train']):,} people | test {n_seen:,} seen + {len(groups['test']) - n_seen:,} "
          f"unseen | {len(edited):,} test people moved in memory_edit.txt")


# ---------------------------------------------------------------- BOOK world
REL = [("works for", "a company in"), ("is a company in", "a city in"), ("is a city in", "a country in"),
       ("is a country in", None)]


def book_note(rng, pool, kinds, n_distract):
    """One note: 1 + n_distract chains person - company - city - country - continent with fresh
    names, facts shuffled, then one question about the first chain."""
    names = rng.sample(pool, 5 * (1 + n_distract))
    chains = [names[i * 5:(i + 1) * 5] for i in range(1 + n_distract)]
    facts = []
    for ch in chains:
        facts += [f"{ch[0]} works for {ch[1]}.", f"{ch[1]} is a company in {ch[2]}.",
                  f"{ch[2]} is a city in {ch[3]}.", f"{ch[3]} is a country in {ch[4]}."]
    rng.shuffle(facts)
    kind = rng.choice(kinds)
    k = int(kind[1])
    ch = chains[0]
    q = (f"Company of {ch[0]}: ", f"City of {ch[0]}'s company: ", f"Country of {ch[0]}'s company: ",
         f"Continent of {ch[0]}'s company: ")[k - 1]
    return " ".join(facts), q, ch[k], kind


def make_book(args, rng):
    used = set(w.capitalize() for w in WORDS)
    pool = name_pool(rng, args.book_names, used)
    out = args.out

    def write(path, n, kinds, r):
        parts, spans, pos = [], [], 0
        for i in range(n):
            facts, q, ans, kind = book_note(r, pool, kinds, args.distract)
            pre = f"<page>\n  <title>Note {i}</title>\n  <text>{facts} Question: {q}"
            d = pre + ans + ".</text>\n</page>\n"
            spans.append(dict(kind=kind, group="book", answer=ans, start=pos + len(pre)))
            parts.append(d)
            pos += len(d)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(parts))
        return spans

    write(os.path.join(out, "book_train.txt"), args.book_n, ("h1", "h2", "h3", "h4"), random.Random(args.seed + 11))
    write(os.path.join(out, "book_small_train.txt"), args.book_small, ("h1", "h2", "h3", "h4"), random.Random(args.seed + 12))
    v = write(os.path.join(out, "book_valid.txt"), 2000, ("h1", "h2", "h3", "h4"), random.Random(args.seed + 13))
    t = write(os.path.join(out, "book_test.txt"), args.book_test, ("h1", "h2", "h3", "h4"), random.Random(args.seed + 14))
    json.dump(v, open(os.path.join(out, "book_valid.json"), "w"))
    json.dump(t, open(os.path.join(out, "book_test.json"), "w"))
    print(f"BOOK world: {args.book_n:,} training notes (fresh names each), {args.book_small:,} in the small "
          f"set, {args.book_test:,} test notes (h1-h4 hops, new names); {args.distract} distractor chains")


def make(args):
    sys.path.insert(0, HERE)
    import hard_residual_lm as tr
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    make_mem(args, rng, tr)
    make_book(args, rng)
    d = args.out.replace("\\", "/")
    base = os.path.basename(os.path.normpath(args.out))          # names of tables and runs follow the folder
    tm, tc = f"{base}mem", f"{base}clo"
    small = (f"--d 256 --layers 4 --heads 4 --batch 32 --lr 0.002 --warmup 500 --rope --arch modern "
             f"--eval_every 1000 --patience 0 --sample 0 --mtp 2 --ema 0.999 --wd_skip_1d 1 --final_eval_windows 256")
    mem_opts = ("--hard_feature --words --cache --cache_keep 8 --doc_hist 1024 --cache_orders 2,3,4,6,8,12 "
                "--inject 3,4 --inject_mode gate --gate_pos 1 --out_mix 1 --senses 1 --related_min 32")
    mem = ["# thinkworld.py MEM: facts only in the memory. Score with thinkworld.py score (see its help).",
           f"@common --data {d}/train.txt --val_file {d}/valid.txt --foreign_tables 1 --lib_path {d}/memory_lib.pt "
           f"--ctx 256 --steps 8000 --dropout 0.1 {small}", "",
           f"@tables {tm} --data {d}/memory.txt --val_file {d}/valid.txt --words --fine_classes --cache --order 6 --long_min 1",
           f"@tables {tc} --data {d}/memory_closure.txt --val_file {d}/valid.txt --words --fine_classes --cache --order 6 --long_min 1",
           "",
           "# no memory: the test people cannot be known at all",
           "alone    | -      |",
           "# tables + document memory: 'Zorbin works for' -> the company (one hop)",
           f"base     | {tm} | {mem_opts}",
           "# + 4 related pages per window (found by the words in the dossier so far)",
           f"related  | {tm} | {mem_opts} --related 4 --related_bytes 512",
           "# the SHORTCUT on purpose: company and city pages list their members",
           f"closure  | {tc} | {mem_opts} --related 4 --related_bytes 512 --lib_path {d}/memory_closure_lib.pt",
           "# the intention head on top (it learns which KIND of word comes: a city, a country)",
           f"intent   | {tm} | {mem_opts} --related 4 --related_bytes 512 --intent 0.1"]
    book = ["# thinkworld.py BOOK: the facts are in the text, fresh names in every note. Score with",
            "#   thinkworld.py score --book (see its help).",
            f"@common --data {d}/book_train.txt --val_file {d}/book_valid.txt --ctx 512 --steps 20000 --dropout 0.1 {small}",
            "",
            "base      | - |",
            "layers8   | - | --layers 8",
            "wide      | - | --wide_mlp 2.5",
            "# GROKKING: a small fixed training set, far past learning it by heart, no dropout,",
            "# strong vs normal weight decay. Watch the test accuracy over the snapshots.",
            f"grok_wd1  | - | --data {d}/book_small_train.txt --steps 100000 --dropout 0.0 --weight_decay 1.0 --snapshot_every 5000",
            f"grok_wd01 | - | --data {d}/book_small_train.txt --steps 100000 --dropout 0.0 --weight_decay 0.1 --snapshot_every 5000"]
    for fn, lines in ((f"{base}_mem.txt", mem), (f"{base}_book.txt", book)):
        with open(os.path.join(HERE, fn), "w") as f:
            f.write("\n".join(lines) + "\n")
    print(f"runs: python ab.py {base}_mem.txt --folder ab_{base}_mem --prefix {base}m")
    print(f"      python ab.py {base}_book.txt --folder ab_{base}_book --prefix {base}b")


# ---------------------------------------------------------------- scoring
def load(tr, path, hard, lib, device):
    """A trained model and its memory (optionally another hard file / library: the edit test)."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = argparse.Namespace(**ck["args"])
    if lib:
        a.lib_path = lib
    hp = hard or (ck.get("hard_path") and os.path.join(os.path.dirname(os.path.abspath(path)), ck["hard_path"]))
    hm = tr.HardModel.load(hp, device).set_runtime(a) if hp else None
    a.dropout = 0.0
    model = tr.build_model(a, hm)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), hm, a, ck.get("step")


def score(args):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, HERE)
    import hard_residual_lm as tr
    d = args.data
    if args.book:
        text_f, spans_f = "book_test.txt", "book_test.json"
    elif args.edit:
        text_f, spans_f = "test_edit.txt", "test_edit.json"
    else:
        text_f, spans_f = "test.txt", "test.json"
    text = np.fromfile(os.path.join(d, text_f), dtype=np.uint8)
    text = np.concatenate([text, np.full(64, 10, dtype=np.uint8)])     # the last windows run past the end
    spans = json.load(open(os.path.join(d, spans_f)))
    rng = random.Random(0)
    by = {}
    for s in spans:
        by.setdefault((s["kind"], s["group"]), []).append(s)
    pick = [s for k in sorted(by) for s in rng.sample(by[k], min(args.n, len(by[k])))]
    text_t = torch.from_numpy(text)
    feats = []
    for f in args.feat:
        g = sorted(glob.glob(f), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p)])
        feats += g or [f]
    rows = []
    for path in feats:
        hard = lib = ""
        if args.edit:                         # the same frozen model, the EDITED memory
            hard, lib = args.edit_hard, os.path.join(d, "memory_edit_lib.pt")
        model, hm, a, step = load(tr, path, hard, lib if (hard or args.edit) else "", args.device)
        if args.edit and hm is None:
            print(f"{path}: no memory - the edit test needs a model with memory")
            continue
        H = hm.hist if hm is not None else 1
        T = a.ctx
        at = T - 24                           # the answer starts here in the window: most context before it
        wf_all = torch.from_numpy(tr.word_features(text, hm.cls_of)[0]) if (hm is not None and hm.word_tabs) else None
        res = {k: [0.0, 0, 0, 0, 0, 0] for k in by}       # bits, bytes, fully right, first right, n, stuck
        for i in range(0, len(pick), args.batch):
            sp = pick[i:i + args.batch]
            st = [s["start"] - at - 1 - H for s in sp]
            buf = tr.gather(text_t, st, H + T + 1).to(args.device).long()
            x, y, fin = tr.split(buf, H)
            hard_in = None
            if hm is not None:
                wf = tr.gather(wf_all, st, *hm.wf_span(T)).to(args.device) if wf_all is not None else None
                with torch.no_grad():
                    hard_in = hm.query(fin, wf, pad=tr.pad_of(st, args.device))
            with torch.no_grad():
                lg = model(x, hard_in).float()
            lp = F.log_softmax(lg, -1)
            for j, s in enumerate(sp):
                n = len(s["answer"])
                yy = y[j, at:at + n]
                ll = lp[j, at:at + n].gather(-1, yy[:, None]).squeeze(-1)
                top = lg[j, at:at + n].argmax(-1)
                r = res[(s["kind"], s["group"])]
                r[0] += float(-ll.sum()) / math.log(2)
                r[1] += n
                r[2] += int(bool((top == yy).all()))
                r[3] += int(bool(top[0] == yy[0]))
                r[4] += 1
                if "old" in s:                # did it give the OLD answer's first letter instead?
                    r[5] += int(top[0].item() == ord(s["old"][0]) and s["old"][0] != s["answer"][0])
        rows.append((os.path.basename(path), step, res))
        del model, hm
    what = "BOOK (facts in the text, fresh names)" if args.book else \
        ("EDITED memory: answers follow the memory?" if args.edit else "MEM (facts only in the memory)")
    print(f"\nthinkworld {what}: up to {args.n} questions per kind and group\n")
    keys = sorted(by)
    print(f"{'model':>34s} {'step':>7s} " + " ".join(f"{k + '/' + g:>14s}" for k, g in keys))
    for name, step, res in rows:
        print(f"{name[-34:]:>34s} {str(step):>7s} " + " ".join(
            f"{100 * res[k][2] / max(1, res[k][4]):6.1f}% {100 * res[k][3] / max(1, res[k][4]):5.1f}%"
            for k in keys))
    print("\nper cell: answers fully right (every byte the first choice), then first letter right.")
    if args.edit:
        print("Edit test: 'right' = the answer FOLLOWS the edited memory (redirect).")
        for name, step, res in rows:
            st = {k: 100 * res[k][5] / max(1, res[k][4]) for k in keys}
            print(f"  {name}: first letter of the OLD answer instead: " + ", ".join(f"{k[0]}/{k[1]} {v:.0f}%" for k, v in st.items()))
    if args.book:
        print("Chance: a random name from the note is right about 1 time in 15 (3 chains x 5 names): ~7%.")
    else:
        n_ans = len(set(s["answer"] for s in spans if s["kind"] in ("h3", "h3b")))
        if n_ans:
            print(f"Chance for a country: about {100 / n_ans:.1f}% (1 of {n_ans} countries).")
    print("Groups: seen = other people trained on the same company/city; unseen = a held-out chain, "
          "only the memory knows it; book = every note has new names.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", default="data/think")
    m.add_argument("--people", type=int, default=12000)
    m.add_argument("--companies", type=int, default=1200)
    m.add_argument("--cities", type=int, default=400)
    m.add_argument("--countries", type=int, default=40)
    m.add_argument("--heldout", type=float, default=0.15, help="share of cities (and their companies) held out")
    m.add_argument("--filler", type=int, default=320,
                   help="bytes about the person before the question (so a bridge at the start lies before the window)")
    m.add_argument("--book_n", type=int, default=60000, help="BOOK training notes (fresh names in each)")
    m.add_argument("--book_small", type=int, default=2000, help="BOOK small training set (grokking)")
    m.add_argument("--book_test", type=int, default=4000)
    m.add_argument("--book_names", type=int, default=30000)
    m.add_argument("--distract", type=int, default=2, help="BOOK: distractor chains per note")
    m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--feat", nargs="+", required=True, help="checkpoints (wildcards allowed, in quotes)")
    s.add_argument("--data", default="data/think")
    s.add_argument("--book", action="store_true", help="the BOOK test (facts in the text)")
    s.add_argument("--edit", action="store_true", help="the redirect test: score with the EDITED memory")
    s.add_argument("--edit_hard", default="",
                   help="--edit: tables of memory_edit.txt (build them once, see the message)")
    s.add_argument("--n", type=int, default=400, help="questions per kind and group")
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.cmd == "score":
        b = os.path.basename(os.path.normpath(args.data))
        args.edit_hard = args.edit_hard or f"runs/{b}_edit_hard.pt"
    if args.cmd == "score" and args.edit and not os.path.exists(args.edit_hard):
        raise SystemExit(f"--edit needs the tables of the edited memory. Build them once (same word classes):\n"
                         f"  python hard_residual_lm.py --mode hard --data {args.data}/memory_edit.txt "
                         f"--val_file {args.data}/valid.txt --words --fine_classes --cache --order 6 --long_min 1 "
                         f"--classes_from runs/ab_{b}mem_hard.pt --tag {b}_edit --out runs --sample 0")
    make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    main()
