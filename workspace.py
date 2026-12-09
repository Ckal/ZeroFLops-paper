"""
workspace.py - Anthropic's "global workspace" measurements, run on our byte model.

After Gurnee, Sofroniew et al., "Verbalizable Representations Form a Global Workspace
in Language Models" (Anthropic, July 2026). Their recipe, adapted to 256 bytes:

  J-LENS    for every layer l: J_l = the average Jacobian of the final residual
            stream (at positions t' >= t) with respect to layer l's stream (at t).
            Reading a layer: softmax(head(norm(J_l h))). One J-vector per byte:
            the rows of head * J_l.
  J-SPACE   the part of a state that is a sparse, non-negative mix of at most
            k = 25 J-vectors. Its share of the variance (they found <= 10% in Claude).
  ABLATION  in a band of layers, at every position, the 10 most active J-vectors
            (not the model's own top-10 answers) are projected out. They found:
            flexible work (multi-step reasoning) breaks, automatic work (fluent
            text, copying, reading facts from a passage) survives.
            CONTROL: the same number of random directions.

What only this model can add (its memory is legible and swappable):
  WHO WRITES THE WORKSPACE  the state is exactly  embedding + memory writes +
            transformer-block writes. We split the J-space content by writer:
            how much of the "workspace" does the counted memory put there?
  AUTOMATIC vs FLEXIBLE by construction: bytes the memory is sure of (copying)
            against first letters of words (a choice) - their dissociation,
            measured in bits per byte.
  COMMITMENT DEPTH  the layer from which the answer stays fixed (logit lens and
            J-lens), per byte kind. Is it two-humped: memory bytes early, hard
            bytes late?
  PARTICIPATION RATIO  how many directions the stream really uses, for the whole
            state, for the memory writes and for the transformer's own writes.
  ONSET     pass several checkpoints (snapshots of one run) to see WHEN this forms.
  TWIN      pass a model without memory (or with a small one, --load_hard) to
            compare two minds at about the same loss.

  python workspace.py --feat runs\\silver_best.pt --test_file data\\enwik8.valid
  python workspace.py --feat runs\\gold_step50000.pt runs\\gold_step100000.pt runs\\gold_best.pt
  python workspace.py --feat runs\\silver_best.pt runs\\p_e8f_alone_best.pt     (the twin)

Writes runs/workspace/<model>.png, workspace.json and a summary table.
An imperfect instrument, like theirs: compare layers, kinds of bytes and models -
not absolute numbers.
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

import analyze as A

LN2 = math.log(2)
KINDS = ["sure", "first", "word", "other"]
KIND_TEXT = {"sure": "memory sure (copying)", "first": "first letters of words",
             "word": "rest of words", "other": "spaces, punctuation, markup"}


# ------------------------------------------------------------------ the model, opened
def _sub(hard, i, j):
    """Rows i:j of a memory answer (logs incl. the --ask table, stats)."""
    lg = A.TR.copy_logs(hard[0], {k: v[i:j] for k, v in hard[0].items()})
    if getattr(lg, "ask", None) is not None:
        lg.ask = lg.ask[i:j]
    return lg, hard[1][i:j]


def forward(model, x, hard, edit=None, keep=False):
    """Model.forward written out. Returns final logits and, with keep=True, the states
    s_0 (input) .. s_L (after each block), the final state (after the last memory
    gate) and the memory part of each state. edit(l, h) -> h changes state l."""
    g = model.gpt
    T = x.shape[1]
    h = g.tok(x)
    if g.pos is not None:
        h = h + g.pos(torch.arange(T, device=x.device))
    emb = h
    mem = torch.zeros_like(h)
    parts, ev = None, None
    if g.extra is not None:
        ev = A.make_extra(model, *hard)
        if getattr(g, "inject_mode", "proj") == "gate":
            parts = [F.linear(e, w) for e, w in zip(ev.split(g.groups, -1), g.extra.weight.split(g.groups, 1))]
            m0 = sum(parts) + g.extra.bias
        else:
            m0 = g.extra(ev)
        h, mem = h + m0, m0
    mid = dict(zip(getattr(g, "inject", []), getattr(g, "extra_mid", [])))
    gate = {l: j for j, l in enumerate(g.inject)} if parts is not None else {}
    cs = A.TR.rope_table(T, g.rope_dh, x.device) if getattr(g, "rope_dh", 0) else None
    if keep and torch.is_grad_enabled() and not h.requires_grad:
        h = h.detach().requires_grad_()
    if edit is not None:
        h = edit(0, h)
    states, mems = [h], [mem]

    def inject(li, h, mem):
        w = mid[li](ev) if li in mid else (g.gate_term(gate[li], h, parts) if li in gate else None)
        return (h, mem) if w is None else (h + w, mem + w)

    for vi, li in enumerate(getattr(g, "order", range(len(g.blocks)))):
        h, mem = inject(li, h, mem)
        h = g.blocks[li](h, cs)
        if vi + 1 == getattr(g, "intent_layer", -1) and getattr(g, "intent_in", None) is not None:
            h = h + g.intent_in(torch.softmax(g.intent_head(h).float(), -1).to(h.dtype))   # --intent_feed
        if vi + 1 == getattr(g, "intent_layer", -1) and getattr(g, "ask_in", None) is not None:
            g._ask = getattr(hard[0], "ask", None) if hard is not None else None
            h = h + g.ask_answer(h)                                                         # --ask
        if edit is not None:
            h = edit(vi + 1, h)
        states.append(h)
        mems.append(mem)
    hf, memf = inject(len(g.blocks), h, mem)
    logs = hard[0] if hard is not None else None
    logits = A.final_logits(model, hf, logs)
    if not keep:
        return logits

    def out_read(s):
        """Read a state the way the model reads its last one: the memory added at the
        output, then the head, then the output mixer (exact for the last layer)."""
        return A.final_logits(model, inject(len(g.blocks), s, s)[0], logs)
    return logits, dict(states=states, final=hf, mems=mems + [memf], emb=emb, out_read=out_read)


def norm_head(model, s):
    g = model.gpt
    return g.head(g.ln(s))


# ------------------------------------------------------------------ the J-lens
def learn_jlens(model, batches, d, dev, chunk=32):
    """J[l] (d x d): mean over position pairs t' >= t of d final(t') / d s_l(t)."""
    for p in model.parameters():
        p.requires_grad_(False)
    n_s = None
    J, pairs = None, 0
    for x, _, hard in batches:
        with torch.enable_grad():
            _, r = forward(model, x, hard, keep=True)
            S, fin = r["states"], r["final"]
            n_s = len(S)
            if J is None:
                J = torch.zeros(n_s, d, d, device=dev)
            B, T, _ = fin.shape
            pairs += B * T * (T + 1) / 2
            for i0 in range(0, d, chunk):
                idx = torch.arange(i0, min(d, i0 + chunk), device=dev)
                E = torch.zeros(len(idx), *fin.shape, device=dev)
                E[torch.arange(len(idx)), :, :, idx] = 1.0
                try:
                    gr = torch.autograd.grad(fin, S, grad_outputs=E, retain_graph=True,
                                             is_grads_batched=True, allow_unused=True)
                    for l, gl in enumerate(gr):
                        if gl is not None:
                            J[l, idx] += gl.sum((1, 2))
                except RuntimeError:                       # no batched backward: one at a time
                    for n_, i in enumerate(idx.tolist()):
                        gr = torch.autograd.grad(fin, S, grad_outputs=E[n_], retain_graph=True, allow_unused=True)
                        for l, gl in enumerate(gr):
                            if gl is not None:
                                J[l, i] += gl.sum((0, 1))
            del r, S, fin
    return J / pairs


def jvectors(model, J):
    """(layers, 256, d) unit J-vectors: rows of head * norm-gain * J_l."""
    g = model.gpt
    W = g.head.weight.float()
    if getattr(g.ln, "weight", None) is not None:
        W = W * g.ln.weight.float()
    U = torch.einsum("vd,lde->lve", W, J)
    return U / U.norm(dim=-1, keepdim=True).clamp(min=1e-9)


def nn_pursuit(X, U, k, exclude=None):
    """Sparse non-negative decomposition X ~ c @ U[sel], greedy (pursuit with a refit).
    X (n, d), U (V, d). exclude (n, V) bool: atoms not allowed. Returns sel (n, k),
    coefficients (n, k) (0 = not used), residual (n, d)."""
    n, d = X.shape
    sc0 = torch.zeros(n, U.shape[0], device=X.device)
    if exclude is not None:
        sc0 = sc0.masked_fill(exclude, float("-inf"))
    sel = torch.zeros(n, 0, dtype=torch.long, device=X.device)
    c = torch.zeros(n, 0, device=X.device)
    r = X
    for _ in range(k):
        sc = r @ U.T + sc0
        if sel.shape[1]:
            sc = sc.scatter(1, sel, float("-inf"))
        sel = torch.cat([sel, sc.argmax(1, keepdim=True)], 1)
        Us = U[sel]                                                     # n, s, d
        G = Us @ Us.transpose(1, 2) + 1e-4 * torch.eye(sel.shape[1], device=X.device)
        c = nnls_fit(G, (Us @ X[..., None]).squeeze(-1))
        r = X - (c[..., None] * Us).sum(1)
    return sel, c, r


def nnls_fit(G, b, rounds=8):
    """Non-negative least squares on the chosen atoms: solve, drop every atom that comes out
    negative, solve again on the rest, until none is negative. The result is an exact least-
    squares fit on its own support, so it never explains less than nothing (simply clipping
    the negative coefficients can - it made the share negative at k = 50)."""
    s = G.shape[-1]
    eye = torch.eye(s, device=G.device)
    act = torch.ones(b.shape, dtype=torch.bool, device=G.device)
    c = torch.zeros_like(b)
    for _ in range(rounds):
        m = act.float()
        Gm = G * (m[:, :, None] * m[:, None, :]) + eye * (1 - m)[:, :, None]
        c = torch.linalg.solve(Gm, b * m)
        neg = act & (c < 0)
        if not bool(neg.any()):
            break
        act = act & ~neg
    return (c * act.float()).clamp(min=0)


def proj_basis(V, valid):
    """Orthonormal basis (n, d, m) of the rows of V (n, m, d); unused rows dropped."""
    Q, R = torch.linalg.qr(V.transpose(1, 2))
    ok = (R.diagonal(dim1=1, dim2=2).abs() > 1e-6) & valid
    return Q * ok[:, None, :].float()


# ------------------------------------------------------------------ helpers
def kinds_of(x, y, logs):
    """Byte kinds: 0 the memory is sure (an expert gives >= 90% to one byte), else
    1 first letter of a word, 2 the rest of a word, 3 everything else."""
    alpha = lambda b: ((b >= 65) & (b <= 90)) | ((b >= 97) & (b <= 122))
    k = torch.full_like(y, 3)
    k = torch.where(alpha(y) & alpha(x), torch.full_like(y, 2), k)
    k = torch.where(alpha(y) & ~alpha(x), torch.full_like(y, 1), k)
    if logs:
        top = torch.stack([v.max(-1).values for v in logs.values()], 0).max(0).values.exp()
        k = torch.where(top >= 0.9, torch.zeros_like(k), k)
    return k


def bits(logits, y):
    return F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1), reduction="none").reshape(y.shape) / LN2


def pr_of(S, sxx, n):
    """Participation ratio (sum of eigenvalues)^2 / sum of squares, from sums."""
    mu = S / n
    C = sxx / n - mu[:, None] * mu[None, :]
    ev = torch.linalg.eigvalsh(C.double()).clamp(min=0)
    return float(ev.sum() ** 2 / (ev ** 2).sum().clamp(min=1e-30))


def per_window(b_, kk):
    """(B, 4, 2): bits sum and count per window and byte kind."""
    return torch.stack([torch.stack([(b_ * (kk == k)).sum(1), (kk == k).sum(1).float()], -1) for k in range(4)], 1).cpu()


def boot_ci(clean, edited, n=1000, seed=0):
    """95% interval of the extra bits per kind, resampling whole windows (paired)."""
    c = clean.reshape(-1, 4, 2).double()
    e = edited.reshape(-1, 4, 2).double()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, c.shape[0], (n, c.shape[0]), generator=g)
    cs, es = c[idx].sum(1), e[idx].sum(1)                                   # n, 4, 2
    dlt = es[..., 0] / es[..., 1].clamp(min=1) - cs[..., 0] / cs[..., 1].clamp(min=1)
    lo, hi = dlt.quantile(0.025, 0), dlt.quantile(0.975, 0)
    return {KINDS[k]: [float(lo[k]), float(hi[k])] for k in range(4)}


def bands_of(L):
    lo, hi = max(1, L // 3 + 1), max(1, (2 * L) // 3)
    return {"mid": list(range(lo, hi + 1)), "wide": list(range(min(2, L), max(min(2, L), L - 1) + 1))}


# ------------------------------------------------------------------ one model
def study(path, args, tr, val_t, kinds_cache, dev):
    model, hm, info = A.load_model(tr, path, args.load_hard if args.load_hard else "", dev)
    g = model.gpt
    d, L = g.head.in_features, len(getattr(g, "order", g.blocks))
    H = hm.hist if hm is not None else 1
    T = info["ctx"]
    starts = tr.val_starts(len(val_t), H, T, args.windows, "spread")    # same predicted bytes for every model
    wf_val = torch.from_numpy(tr.word_features(val_t.numpy(), hm.cls_of)[0]) if (hm is not None and hm.word_tabs) else None
    q = T // 2
    batches = []
    for bi in range(0, len(starts), args.batch):
        st = starts[bi:bi + args.batch]
        buf = tr.gather(val_t, st, H + T + 1).to(dev).long()
        x, y, fin = tr.split(buf, H)
        hard = None
        if hm is not None:
            wf = tr.gather(wf_val, st, *hm.wf_span(T)).to(dev) if wf_val is not None else None
            with torch.no_grad():
                hard = hm.query(fin, wf, pad=tr.pad_of(st, dev))
        batches.append((x, y, hard))
    # byte kinds always come from ONE memory (the first memory model's), on this model's own
    # windows - so every model is judged on the same definition of "memory sure"
    if hm is not None and "ref" not in kinds_cache:
        kinds_cache["ref"] = (hm, wf_val)
    kinds = []
    for bi, (x, y, hard) in enumerate(batches):
        logs = None
        if "ref" in kinds_cache:
            rh, rwf = kinds_cache["ref"]
            if rh is hm:
                logs = hard[0]
            else:
                st = starts[bi * args.batch:(bi + 1) * args.batch]
                st_r = [s_ - (rh.hist - H) for s_ in st]               # same predicted bytes, the memory's history
                fin_r = tr.split(tr.gather(val_t, st_r, rh.hist + T + 1).to(dev).long(), rh.hist)[2]
                wf_r = tr.gather(rwf, st_r, *rh.wf_span(T)).to(dev) if rwf is not None else None
                with torch.no_grad():
                    logs = rh.query(fin_r, wf_r, pad=tr.pad_of(st_r, dev))[0]
        kinds.append(kinds_of(x, y, logs))

    tag = os.path.splitext(os.path.basename(path))[0]
    jpath = os.path.join(args.out, f"jlens_{tag}.pt")
    t0 = time.time()
    if os.path.exists(jpath) and not args.relearn:
        J = torch.load(jpath, map_location=dev)
    else:
        jb = []
        for x, y, hard in batches[:max(1, args.jac_windows // args.batch)]:
            for i in range(0, x.shape[0], args.jac_batch):
                jb.append((x[i:i + args.jac_batch], None,
                           None if hard is None else _sub(hard, i, i + args.jac_batch)))
        J = learn_jlens(model, jb, d, dev)
        torch.save(J, jpath)
    U = jvectors(model, J)
    print(f"\n=== {path} (step {info.get('step')}) | {L} layers, d {d} | J-lens ready ({time.time() - t0:.0f}s)")

    # ---- clean pass: everything that needs no intervention
    nS = L + 1
    acc = {"output path": torch.zeros(nS), "jlens": torch.zeros(nS)}
    commit = {lt: {k: torch.zeros(nS + 1) for k in range(4)} for lt in acc}
    share = torch.zeros(nS)
    act = torch.zeros(nS)
    tot = torch.zeros(nS)
    who = torch.zeros(nS, 3)                       # embedding, memory, blocks: share of the J-space part
    sums = {w: [torch.zeros(nS, d, device=dev, dtype=torch.float64), torch.zeros(nS, d, d, device=dev, dtype=torch.float64)]
            for w in ("state", "memory", "blocks")}
    mus = None
    kb = {k: [0.0, 0] for k in range(4)}
    n_pos, n_sub = 0, 0
    clean_logits = []
    cka_rows = [[] for _ in range(nS)]           # states of up to 4096 positions per layer
    per_win_clean = []                            # bits sum and count per window and kind (error bars)
    with torch.no_grad():
        # means of the state and its writers per layer (for centring)
        mu_s = torch.zeros(nS, d, device=dev); mu_m = torch.zeros(nS, d, device=dev); mu_e = torch.zeros(d, device=dev)
        cnt = 0
        for x, y, hard in batches:
            _, r = forward(model, x, hard, keep=True)
            for l in range(nS):
                mu_s[l] += r["states"][l][:, q:].float().sum((0, 1))
                mu_m[l] += r["mems"][l][:, q:].float().sum((0, 1))
            mu_e += r["emb"][:, q:].float().sum((0, 1))
            cnt += x.shape[0] * (x.shape[1] - q)
        mu_s, mu_m, mu_e = mu_s / cnt, mu_m / cnt, mu_e / cnt
        for bi, (x, y, hard) in enumerate(batches):
            lg, r = forward(model, x, hard, keep=True)
            clean_logits.append(lg)
            kk = kinds[bi][:, q:]
            b_ = bits(lg, y)[:, q:]
            for k in range(4):
                m = kk == k
                kb[k][0] += float(b_[m].sum()); kb[k][1] += int(m.sum())
            per_win_clean.append(per_window(b_, kk))
            if sum(len(c) for c in cka_rows[0]) < 4096:
                for l in range(nS):
                    cka_rows[l].append(r["states"][l][:, q::args.stride].float().reshape(-1, d))
            top = lg[:, q:].argmax(-1)
            yq = y[:, q:]
            agree = {lt: [] for lt in acc}
            for l in range(nS):
                s = r["states"][l]
                for lt in acc:
                    a = (r["out_read"](s) if lt == "output path" else norm_head(model, s.float() @ J[l].T))
                    a = a[:, q:].argmax(-1)
                    acc[lt][l] += float((a == yq).float().sum())
                    agree[lt].append(a == top)
            for lt in agree:
                ag = torch.stack(agree[lt], 0).long()                            # nS, B, T
                trailing = ag.flip(0).cumprod(0).sum(0)                          # agreeing states at the end
                first = nS - trailing                                            # nS = never (only at the output)
                for k in range(4):
                    commit[lt][k] += torch.bincount(first[kk == k].flatten(), minlength=nS + 1).float().cpu()
            n_pos += yq.numel()
            # J-space on a subsample of positions
            sub = (slice(None), slice(q, None, args.stride))
            emb = r["emb"][sub].float().reshape(-1, d) - mu_e
            for l in range(nS):
                X = r["states"][l][sub].float().reshape(-1, d) - mu_s[l]
                M = r["mems"][l][sub].float().reshape(-1, d) - mu_m[l]
                Bk = X - M - emb                                                 # what the blocks wrote
                for i0 in range(0, X.shape[0], 2048):
                    Xi = X[i0:i0 + 2048]
                    sel, c, res = nn_pursuit(Xi, U[l], args.k)
                    share[l] += float((Xi.pow(2).sum() - res.pow(2).sum()))
                    tot[l] += float(Xi.pow(2).sum())
                    act[l] += float((c > 1e-3 * c.max(1, keepdim=True).values.clamp(min=1e-9)).float().sum())
                    Q = proj_basis(U[l][sel], c > 0)
                    P = lambda Z: (Q @ (Q.transpose(1, 2) @ Z[..., None])).squeeze(-1)
                    PX = P(Xi)
                    den = PX.pow(2).sum().clamp(min=1e-9)
                    for w, Z in enumerate((emb[i0:i0 + 2048], M[i0:i0 + 2048], Bk[i0:i0 + 2048])):
                        who[l, w] += float((P(Z) * PX).sum() / den) * Xi.shape[0]
                for w, Z in (("state", X), ("memory", M), ("blocks", Bk)):
                    Zd = Z.double()
                    sums[w][0][l] += Zd.sum(0)
                    sums[w][1][l] += Zd.T @ Zd
            n_sub += X.shape[0]
    res = dict(model=path, step=info.get("step"), layers=L, d=d, positions=n_pos)
    res["bits"] = {KINDS[k]: kb[k][0] / max(1, kb[k][1]) for k in range(4)}
    res["share_of_bytes"] = {KINDS[k]: kb[k][1] / max(1, n_pos) for k in range(4)}
    res["bits_all"] = sum(v[0] for v in kb.values()) / max(1, n_pos)
    res["lens_acc"] = {lt: (acc[lt] / n_pos).tolist() for lt in acc}
    res["jspace_share"] = (share / tot.clamp(min=1e-9)).tolist()
    res["active_jvectors"] = (act / max(1, n_sub)).tolist()
    res["who_writes"] = {w: (who[:, i] / max(1, n_sub)).tolist() for i, w in enumerate(("embedding", "memory", "blocks"))}
    res["pr"] = {w: [0.0 if (w == "blocks" and l == 0) else pr_of(sums[w][0][l], sums[w][1][l], n_sub)
                     for l in range(nS)] for w in sums}      # no block has written at the input
    res["commit"] = {lt: {KINDS[k]: (commit[lt][k] / commit[lt][k].sum().clamp(min=1)).tolist() for k in range(4)}
                     for lt in commit}
    Z = [torch.cat(c)[:4096] for c in cka_rows]
    Z = [z - z.mean(0) for z in Z]
    G = [z @ z.T for z in Z]
    nrm = [g.norm() for g in G]
    res["cka"] = [[float((G[i] * G[j]).sum() / (nrm[i] * nrm[j]).clamp(min=1e-9)) for j in range(nS)] for i in range(nS)]
    pwc = torch.stack(per_win_clean)                                          # batches, B, 4, 2

    # ---- ablations: J-space (their test) and random directions (control)
    bands = bands_of(L)
    res["ablation"] = {}
    res["ablation_ci"] = {}
    for bname, band in bands.items():
        removed = {}                                   # how much the J-space ablation took away, per batch and layer
        for kind in ("jspace", "random"):
            gen = torch.Generator(device=dev).manual_seed(0)
            kb2 = {k: [0.0, 0] for k in range(4)}
            pw = []
            for bi, (x, y, hard) in enumerate(batches):
                excl_top = clean_logits[bi].topk(10, -1).indices                     # B, T, 10

                def edit(l, h, excl_top=excl_top, bi=bi):
                    if l not in band:
                        return h
                    B_, T_, _ = h.shape
                    X = h.float().reshape(-1, d) - mu_s[l]
                    if kind == "jspace":
                        ex = torch.zeros(X.shape[0], 256, dtype=torch.bool, device=dev)
                        ex.scatter_(1, excl_top.reshape(-1, 10), True)
                        outs = []
                        for i0 in range(0, X.shape[0], 2048):
                            sel, c, _ = nn_pursuit(X[i0:i0 + 2048], U[l], args.k, ex[i0:i0 + 2048])
                            cv, ci = c.topk(args.k_ablate, 1)
                            Q = proj_basis(U[l][sel.gather(1, ci)], cv > 0)
                            Xi = X[i0:i0 + 2048]
                            outs.append(Xi - (Q @ (Q.transpose(1, 2) @ Xi[..., None])).squeeze(-1))
                        Xn = torch.cat(outs)
                        removed[(bi, l)] = (X - Xn).norm(dim=1)
                    else:                    # control: 10 random directions, the SAME amount taken away
                        V = torch.randn(X.shape[0], args.k_ablate, d, device=dev, generator=gen)
                        Q = proj_basis(V, torch.ones(X.shape[0], args.k_ablate, dtype=torch.bool, device=dev))
                        D = (Q @ (Q.transpose(1, 2) @ X[..., None])).squeeze(-1)
                        D = D / D.norm(dim=1, keepdim=True).clamp(min=1e-9) * removed[(bi, l)][:, None]
                        Xn = X - D
                    return (Xn + mu_s[l]).reshape(B_, T_, d).to(h.dtype)

                with torch.no_grad():
                    lg = forward(model, x, hard, edit=edit)
                b_ = bits(lg, y)[:, q:]
                kk = kinds[bi][:, q:]
                for k in range(4):
                    m = kk == k
                    kb2[k][0] += float(b_[m].sum()); kb2[k][1] += int(m.sum())
                pw.append(per_window(b_, kk))
            res["ablation"][f"{bname}:{kind}"] = {KINDS[k]: kb2[k][0] / max(1, kb2[k][1]) - res["bits"][KINDS[k]]
                                                  for k in range(4)}
            res["ablation_ci"][f"{bname}:{kind}"] = boot_ci(pwc, torch.stack(pw))
    res["bands"] = bands

    # ---- swap (their Soccer -> Rugby test): move the J-space weight of the model's first
    # choice onto its second choice, in the middle band. Does the answer follow?
    res["swap"] = {}
    band = bands["mid"]
    for alpha in (1.0, 2.0):
        for kind in ("jspace", "random"):
            gen = torch.Generator(device=dev).manual_seed(1)
            hit = torch.zeros(4); cnt = torch.zeros(4)
            for bi, (x, y, hard) in enumerate(batches):
                t2 = clean_logits[bi].topk(2, -1).indices                            # B, T, 2

                def edit(l, h, t2=t2):
                    if l not in band:
                        return h
                    X = h.float() - mu_s[l]
                    ua, ub = U[l][t2[..., 0]], U[l][t2[..., 1]]                      # B, T, d
                    c = (X * ua).sum(-1, keepdim=True).clamp(min=0)
                    D = ub - ua
                    if kind == "random":
                        r_ = torch.randn(D.shape, device=dev, generator=gen)
                        D = r_ / r_.norm(dim=-1, keepdim=True) * D.norm(dim=-1, keepdim=True)
                    return (h.float() + alpha * c * D).to(h.dtype)

                with torch.no_grad():
                    lg = forward(model, x, hard, edit=edit)
                ok = (lg[:, q:].argmax(-1) == t2[:, q:, 1])
                kk = kinds[bi][:, q:]
                for k in range(4):
                    m = kk == k
                    hit[k] += float(ok[m].sum()); cnt[k] += int(m.sum())
            res["swap"][f"a{alpha:g}:{kind}"] = {KINDS[k]: float(hit[k] / cnt[k].clamp(min=1)) for k in range(4)}
    del model, hm, batches
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    return res


# ------------------------------------------------------------------ printing and pictures
def report(r):
    L = r["layers"]
    print(f"bits per byte {r['bits_all']:.4f} on {r['positions']:,} bytes:  " +
          "  ".join(f"{KIND_TEXT[k]} {r['bits'][k]:.3f} ({100 * r['share_of_bytes'][k]:.0f}% of bytes)" for k in KINDS))
    print("\nlayer   J-space share  active J-vectors  next byte right: output path / J-lens   "
          "workspace written by: input / memory / blocks   directions used (PR): state / memory / blocks")
    for l in range(L + 1):
        w = r["who_writes"]
        print(f"{('input' if l == 0 else str(l)):>5s}   {100 * r['jspace_share'][l]:10.1f}%  {r['active_jvectors'][l]:12.1f}"
              f"      {100 * r['lens_acc']['output path'][l]:9.1f}% / {100 * r['lens_acc']['jlens'][l]:5.1f}%"
              f"          {100 * w['embedding'][l]:6.0f}% / {100 * w['memory'][l]:4.0f}% / {100 * w['blocks'][l]:4.0f}%"
              f"          {r['pr']['state'][l]:7.1f} / {r['pr']['memory'][l]:5.1f} / {r['pr']['blocks'][l]:5.1f}")
    print("\ncommitment: from which layer on the answer stays the model's final answer "
          "(each layer read through the output path: memory at the output, head, mixer)")
    labels = ["in"] + [str(l) for l in range(1, L + 1)]
    print("   " + " ".join(f"{s:>5s}" for s in labels) + "   <- layer")
    for k in KINDS:
        h = r["commit"]["output path"][k][:-1]
        print(f"   " + " ".join(f"{100 * v:5.0f}" for v in h) + f"   % of {KIND_TEXT[k]}")
    jl = {k: r["commit"]["jlens"][k][-1] for k in KINDS}
    print("   with the pure J-lens (their readout, no memory at the output) the answer is never fixed for: " +
          ", ".join(f"{100 * v:.0f}% of {k}" for k, v in jl.items()))
    print("\nablation: extra bits per byte when 10 directions are removed in a band of layers "
          "[95% interval over windows]")
    print("   (random = 10 random directions with the SAME amount taken away: the matched-norm control)")
    for key, v in r["ablation"].items():
        b, kind = key.split(":")
        ci = r["ablation_ci"][key]
        print(f"   {kind:7s} band {b:4s} (layers {r['bands'][b][0]}-{r['bands'][b][-1]}):  " +
              "  ".join(f"{k} {v[k]:+.3f} [{ci[k][0]:+.3f},{ci[k][1]:+.3f}]" for k in KINDS))
    print("\nswap: the J-space weight of the first choice moved to the second choice (middle band).")
    print("   share of bytes where the answer then IS the second choice (random = same size, random direction)")
    for key, v in r["swap"].items():
        a, kind = key.split(":")
        print(f"   {kind:7s} strength {a[1:]:>3s}:  " + "  ".join(f"{k} {100 * v[k]:5.1f}%" for k in KINDS))
    print("\nlayer similarity (linear CKA; blocks of similar layers = stages of processing)")
    labels = ["in"] + [str(l) for l in range(1, L + 1)]
    print("        " + " ".join(f"{s:>5s}" for s in labels))
    for i, row in enumerate(r["cka"]):
        print(f"   {labels[i]:>4s} " + " ".join(f"{v:5.2f}" for v in row))


def plot(r, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]               # fixed order, colour-blind safe
    L = r["layers"]
    xs = list(range(L + 1))
    xl = ["in"] + [str(l) for l in range(1, L + 1)]
    fig, ax = plt.subplots(3, 3, figsize=(15, 12.5), dpi=140)
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25, linewidth=0.6)
    a = ax[0, 0]
    a.plot(xs, [100 * v for v in r["jspace_share"]], color=C[0], lw=2, marker="o", ms=5)
    a.set_title("J-space share of the state's variance (k = 25)")
    a.set_ylabel("%"); a.set_ylim(0, 100); a.set_xticks(xs, xl); a.set_xlabel("layer")
    a = ax[0, 1]
    a.plot(xs, [100 * v for v in r["lens_acc"]["output path"]], color=C[0], lw=2, marker="o", ms=5,
           label="read through the output path")
    a.plot(xs, [100 * v for v in r["lens_acc"]["jlens"]], color=C[1], lw=2, marker="s", ms=5, label="J-lens")
    a.set_title("next byte right, reading each layer"); a.set_ylabel("%"); a.set_ylim(0, 100); a.set_xticks(xs, xl)
    a.set_xlabel("layer"); a.legend(frameon=False)
    a = ax[0, 2]
    w = r["who_writes"]
    bot = np.zeros(L + 1)
    for i, (n, lab) in enumerate((("embedding", "byte input"), ("memory", "counted memory"), ("blocks", "transformer blocks"))):
        v = 100 * np.array(w[n])
        a.bar(xs, v, bottom=bot, color=C[i], width=0.7, label=lab, edgecolor="white", linewidth=1)
        bot = bot + v
    a.set_title("who wrote the workspace content"); a.set_ylabel("% of the J-space part")
    a.set_ylim(0, 125); a.set_xticks(xs, xl); a.set_xlabel("layer")
    a.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    a = ax[1, 0]
    lab2 = ["in"] + [str(l) for l in range(1, L + 1)]
    xx = np.arange(L + 1)
    for i, k in enumerate(KINDS):
        a.plot(xx, [100 * v for v in r["commit"]["output path"][k][:-1]], color=C[i], lw=2, marker="o", ms=4,
               label=KIND_TEXT[k])
    a.set_title("from which layer the answer is fixed"); a.set_ylabel("% of bytes of that kind")
    a.set_xticks(xx, lab2); a.set_xlabel("layer"); a.legend(frameon=False, fontsize=8)
    a = ax[1, 1]
    keys = list(r["ablation"].keys())
    width = 0.8 / len(KINDS)
    for i, k in enumerate(KINDS):
        v = np.array([r["ablation"][kk][k] for kk in keys])
        ci = np.array([r["ablation_ci"][kk][k] for kk in keys])
        a.bar(np.arange(len(keys)) + (i - 1.5) * width, v, width=width * 0.9, color=C[i], label=KIND_TEXT[k],
              yerr=np.abs(np.stack([v - ci[:, 0], ci[:, 1] - v])), error_kw=dict(lw=0.8, ecolor="#444"))
    a.axhline(0, color="#888", lw=0.8)
    a.set_xticks(range(len(keys)), [kk.replace(":", "\n") for kk in keys])
    a.set_title("cost of removing 10 directions"); a.set_ylabel("extra bits per byte"); a.legend(frameon=False, fontsize=8)
    a = ax[1, 2]
    for i, (n, lab) in enumerate((("state", "whole state"), ("memory", "memory writes"), ("blocks", "block writes"))):
        a.plot(xs, r["pr"][n], color=C[i], lw=2, marker="o", ms=5, label=lab)
    a.set_title("directions really used (participation ratio)"); a.set_xticks(xs, xl); a.set_xlabel("layer")
    a.legend(frameon=False, fontsize=8)
    a = ax[2, 0]
    keys = list(r["swap"].keys())
    for i, k in enumerate(KINDS):
        a.bar(np.arange(len(keys)) + (i - 1.5) * width, [100 * r["swap"][kk][k] for kk in keys], width=width * 0.9,
              color=C[i], label=KIND_TEXT[k])
    a.set_xticks(range(len(keys)), [kk.replace("a", "strength ", 1).replace(":", "\n") for kk in keys])
    a.set_title("swap 1st choice -> 2nd choice in the J-space"); a.set_ylabel("% of bytes that follow")
    a.legend(frameon=False, fontsize=8)
    a = ax[2, 1]
    im = a.imshow(np.array(r["cka"]), cmap="Blues", vmin=0, vmax=1)
    a.set_xticks(xs, xl); a.set_yticks(xs, xl); a.grid(False)
    a.set_title("layer similarity (linear CKA)")
    fig.colorbar(im, ax=a, fraction=0.046)
    ax[2, 2].axis("off")
    fig.suptitle(f"{os.path.basename(r['model'])} (step {r['step']}): {r['bits_all']:.4f} bits per byte", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feat", nargs="+", required=True, help="one or more checkpoints (snapshots, twins)")
    ap.add_argument("--load_hard", default="", help="another hard file for the memory models (a smaller memory)")
    ap.add_argument("--test_file", default="data/enwik8.valid")
    ap.add_argument("--windows", type=int, default=48)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--jac_windows", type=int, default=16, help="windows for learning the J-lens")
    ap.add_argument("--jac_batch", type=int, default=2)
    ap.add_argument("--k", type=int, default=25, help="J-vectors per position in the J-space")
    ap.add_argument("--k_ablate", type=int, default=10)
    ap.add_argument("--stride", type=int, default=4, help="J-space on every Nth position")
    ap.add_argument("--relearn", action="store_true", help="learn the J-lens again")
    ap.add_argument("--out", default="runs/workspace")
    ap.add_argument("--trainer", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    tr = A.TR = A.load_trainer(args.trainer or os.path.join(here, "hard_residual_lm.py"))
    os.makedirs(args.out, exist_ok=True)
    val = np.fromfile(args.test_file, dtype=np.uint8)
    val_t = torch.from_numpy(val)
    cache, results = {}, []
    for p in args.feat:
        r = study(p, args, tr, val_t, cache, args.device)
        report(r)
        tag = os.path.splitext(os.path.basename(p))[0]
        plot(r, os.path.join(args.out, f"{tag}.png"))
        results.append(r)
    if len(results) > 1:
        print("\n=== side by side (onset over snapshots, or two minds at about the same loss)")
        print(f"{'model':>28s} {'step':>8s} {'bits':>7s} {'J-share':>8s} {'memory writes':>14s} "
              f"{'PR state':>9s} {'PR blocks':>10s} {'commit sure':>12s} {'commit first':>13s} "
              f"{'J-abl first':>12s} {'J-abl sure':>11s} {'rand first':>11s} {'swap first':>11s} {'swap sure':>10s}")
        for r in results:
            L = r["layers"]
            m = L // 2
            med = lambda h: next(i for i, c in enumerate(np.cumsum(h)) if c >= 0.5)
            ab, rb = r["ablation"]["wide:jspace"], r["ablation"]["wide:random"]
            print(f"{os.path.basename(r['model'])[-28:]:>28s} {str(r['step']):>8s} {r['bits_all']:7.4f} "
                  f"{100 * r['jspace_share'][m]:7.1f}% {100 * r['who_writes']['memory'][m]:13.0f}% "
                  f"{r['pr']['state'][m]:9.1f} {r['pr']['blocks'][m]:10.1f} "
                  f"{med(r['commit']['output path']['sure']):12d} {med(r['commit']['output path']['first']):13d} "
                  f"{ab['first']:+12.3f} {ab['sure']:+11.3f} {rb['first']:+11.3f} "
                  f"{100 * r['swap']['a2:jspace']['first']:10.1f}% {100 * r['swap']['a2:jspace']['sure']:9.1f}%")
        print(f"(J-share, memory writes and PR at layer {results[0]['layers'] // 2}; commit = median layer; "
              f"ablation = band 'wide'; swap = strength 2)")
    with open(os.path.join(args.out, "workspace.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"\npictures and workspace.json -> {args.out}")
    print("Reading it: Anthropic found the workspace small (<= 10% of the variance) and needed for flexible work,")
    print("not for automatic work. Here: if removing J-space directions costs first letters much more than")
    print("memory-sure bytes - and much more than removing random directions - the same split holds in a")
    print("27M byte model, and the memory column shows how much of that workspace the counts write.")


if __name__ == "__main__":
    main()
