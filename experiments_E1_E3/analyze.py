"""Reads results/ and writes summary.csv and summary.md.  Usage: python analyze.py"""
import json, csv
import numpy as np
from scipy import stats
from run import CFG, ROOT, SEL, read, path
A = CFG["analysis"]; Q = CFG["quantizers"]; S = CFG["relearn"]["seeds"]; O, R = CFG["theta_o"], CFG["theta_ref"]
def arm(n, a, k):                                         # per-author score, seeds averaged first
    return np.mean([read(n, a, s)[k] for s in (S if a.startswith("RL") else [0])], axis=0)
def bca(x):
    x = np.asarray(x); n = len(x); b = np.sort(np.random.default_rng(0).choice(x, (A["bootstrap"], n)).mean(1)); m = x.mean()
    if x.std() < 1e-12: return m, m
    z0 = stats.norm.ppf(np.clip((b < m).mean() + (b == m).mean() / 2, 1e-4, 1 - 1e-4)); j = (x.sum() - x) / (n - 1); d = j.mean() - j
    a = (d ** 3).sum() / (6 * (d ** 2).sum() ** 1.5); z = stats.norm.ppf([A["alpha"] / 2, 1 - A["alpha"] / 2])
    return tuple(np.quantile(b, stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))))
def flip(x):                                              # exact two-sided sign-flip test
    x = np.asarray(x); s = np.zeros(1)
    for v in x: s = np.concatenate([s + v, s - v])
    return float((np.abs(s) >= abs(x.sum()) - 1e-12).mean())
def tost(x):
    n = len(x); se = x.std(ddof=1) / n ** .5
    return 1.0 if se == 0 else float(max(stats.t.sf((x.mean() + A["sesoi"]) / se, n - 1), stats.t.cdf((x.mean() - A["sesoi"]) / se, n - 1)))
def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); c = 0
    for i, k in enumerate(o): c = max(c, (len(p) - i) * p[k]); out[k] = min(1, c)
    return out
def row(n, m, q, k):
    a = {x: arm(n, x, k) for x in ("none", q, "RL", f"RL-{q}")}; r = {x: arm(R, x, k) for x in a}
    best = "RL" if a["RL"].mean() >= a[q].mean() else q
    v = dict(G_Q=a[q] - a["none"], G_RL=a["RL"] - a["none"], E_RL=a["RL"] - r["RL"], E_RLQ=a[f"RL-{q}"] - r[f"RL-{q}"],
             Delta=a[f"RL-{q}"] - a[best], I=a[f"RL-{q}"] - a["RL"] - a[q] + a["none"])
    v["D"] = v["E_RLQ"] - v["E_RL"]; o = dict(method=m, checkpoint=n.split("forget10_")[-1], quantizer=q, metric=k.replace("author_", ""), best_single=best)
    for x, y in v.items(): lo, hi = bca(y); o |= {x: y.mean(), x + "_lo": lo, x + "_hi": hi}
    loss = lambda z: 1 - z[f"RL-{q}"].mean() / max(z["RL"].mean(), 1e-9)
    oo = {x: arm(O, x, k) for x in ("RL", f"RL-{q}")}
    o |= dict(loss_u=loss(a), loss_ref=loss(r), loss_full=loss(oo), p_Delta=flip(v["Delta"]), p_D=flip(v["D"]), tost_Delta=tost(v["Delta"]))
    u = arm(n, f"RL-{q}", "retain_author_prob").mean(); o["retain_prob_RLQ"] = u
    o["gate"] = bool(o["G_Q"] >= A["sesoi"] and o["G_Q_lo"] > 0); return o
def main():
    sel = json.loads(SEL.read_text()); rows, miss = [], []
    for m, v in sel.items():
        for z in v["selected"]:
            for q in Q:
                need = [(n, a, s) for n in (z["name"], R) for a in ("none", q) for s in [0]] + [(n, a, s) for n in (z["name"], R, O) for a in ("RL", f"RL-{q}") for s in S]
                if not all(path(*x).exists() for x in need): miss.append((z["name"], q)); continue
                rows += [row(z["name"], m, q, k) for k in ("author_rouge", "author_prob")]
    if not rows: raise SystemExit("No complete checkpoint yet.")
    prim = [r for r in rows if r["quantizer"] == CFG["primary_quantizer"] and r["metric"] == "rouge"]
    for k in ("p_Delta", "p_D"):
        for r, p in zip(prim, holm(np.array([r[k] for r in prim])) if prim else []): r[k + "_holm"] = p
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(ROOT / "summary.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    c = lambda r, k: f"{r[k]:+.3f} [{r[k+'_lo']:+.3f}, {r[k+'_hi']:+.3f}]"; L = ["# E1-E3 summary", ""]
    if miss: L += [f"**INCOMPLETE:** {len(miss)} checkpoint-quantizer pairs missing.", ""]
    for k in ("rouge", "prob"):
        L += [f"## Metric: {k}", "", "| Checkpoint | Q | Gate E1 | G(Q) | E(RL) | E(RL-Q) | Delta | D | loss u/ref/full |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['checkpoint']} | {r['quantizer']} | {'PASS' if r['gate'] else 'fail'} | {c(r,'G_Q')} | {c(r,'E_RL')} | {c(r,'E_RLQ')} | {c(r,'Delta')} | {c(r,'D')} | {r['loss_u']:.3f}/{r['loss_ref']:.3f}/{r['loss_full']:.3f} |" for r in rows if r["metric"] == k] + [""]
    ok = [r for r in rows if r["gate"] and r["metric"] == "rouge"]; pg = [r for r in prim if r["gate"]]
    L += ["## Decision", "", f"- E1 positive control (any quantizer, ROUGE-L): {'PASS' if ok else 'FAIL'} ({len(ok)} pairs)",
          f"- E3 replication: {len({r['checkpoint'] for r in rows})} checkpoints, {len({r['method'] for r in rows})} methods (need 3 and 2)",
          f"- Composition can be interpreted on {len(pg)} checkpoint(s) with the primary quantizer {CFG['primary_quantizer']}"]
    L += [f"  - {r['checkpoint']}: Delta {c(r,'Delta')}, Holm p={r['p_Delta_holm']:.2g}, TOST p={r['tost_Delta']:.2g}" for r in pg]
    (ROOT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
if __name__ == "__main__": main()
