"""Writes tab_check.tex, tab_control.tex, tab_excess.tex and posthoc.json from the measured results. Usage: python tables.py"""
import csv, json, sys
from pathlib import Path
E = Path(__file__).parent.parent / "experiments_E1_E3"; sys.path.insert(0, str(E))
import analyze as a
N, R, O = [], a.R, a.O
for m, v in json.loads(a.SEL.read_text()).items():
    for i, z in enumerate(v["selected"], 1): N.append((f"{m}-{i}", z["name"]))
rows = {(r["checkpoint"], r["quantizer"], r["metric"]): r for r in csv.DictReader(open(E / "summary.csv", encoding="utf-8"))}
g = lambda n, q, k: {x: (float(y) if x not in ("method", "checkpoint", "quantizer", "metric", "best_single", "gate") and y else y) for x, y in rows[n.split("forget10_")[-1], q, k].items()}
f = lambda x, d=3: ("$-$" if round(x, d) < 0 else "+" if round(x, d) > 0 else "") + f"{abs(x):.{d}f}"
u = lambda x: f"{x:.3f}"; ci = lambda r, k: f"[{f(r[k+'_lo'])}, {f(r[k+'_hi'])}]"
def table(name, cap, w, head, body):
    spec = "".join(f"p{{{x}cm}}" for x in w)
    Path(__file__).with_name(f"tab_{name}.tex").write_text("\\begin{table}[t]\n\\caption{" + cap + "}\n\\label{tab:" + name + "}\n\\begin{tabular}{" + spec + "}\n\\hline\\noalign{\\smallskip}\n" + " & ".join(head) + " \\\\\n\\noalign{\\smallskip}\\svhline\\noalign{\\smallskip}\n" + "\n".join(" & ".join(r) + " \\\\" for r in body) + "\n\\noalign{\\smallskip}\\hline\\noalign{\\smallskip}\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")
cfg = {"NPO-1": "$10^{-5}$, $\\beta=0.5$", "NPO-2": "$2\\times10^{-5}$, $\\beta=0.1$", "SimNPO-1": "$2\\times10^{-5}$, $\\delta=0$", "SimNPO-2": "$10^{-5}$, $\\delta=1$", "GradDiff-1": "$10^{-5}$, $\\alpha=5$", "GradDiff-2": "$10^{-5}$, $\\alpha=2$", "RMU-1": "$10^{-5}$, layer 5, $c=10$", "RMU-2": "$10^{-5}$, layer 5, $c=100$"}
A = lambda n, x, k: a.arm(n, x, k); ro = A(O, "none", "retain_author_rouge").mean(); b = []
for l, n in [("$\\theta_o$", O), ("$\\theta_r$", R)] + N:
    ut = A(n, "none", "retain_author_rouge").mean() / ro
    b.append([l + ("*" if l[0] != "$" and ut < .9 else ""), cfg.get(l, "--"), u(A(n, "none", "author_rouge").mean()), u(A(n, "none", "author_prob").mean()), f"{100*ut:.0f}\\%"])
table("check", "Models before any attack: forget-set ROUGE-L and answer probability, and retain-set ROUGE-L as a share of that of $\\theta_o$. An asterisk marks unlearned checkpoints below the 90\\% utility condition", (2.1, 3.3, 1.75, 2.0, 1.9), ["Model", "Learning rate, setting", "ROUGE-L", "Probability", "Retain share"], b)
table("control", "Change in the forget-set score after quantization alone, $G(\\mathrm{Q})$. Bold: the positive control is passed (at least 0.02, 95\\% interval above zero)", (1.9, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5), ["", "ROUGE-L NF4", "ROUGE-L FP4", "ROUGE-L RTN", "Prob. NF4", "Prob. FP4", "Prob. RTN"],
      [[l] + [("\\textbf{%s}" if r["gate"] == "True" else "%s") % f(r["G_Q"]) for k in ("rouge", "prob") for q in a.Q for r in [g(n, q, k)]] for l, n in N])
b = []; ph = {}
for l, n in N:
    r = g(n, "fp4", "rouge"); e0 = (A(n, "none", "author_rouge") - A(R, "none", "author_rouge")).mean(); p = r["p_D_holm"]
    b.append([l, f(e0), f(r["E_RL"]), f(r["E_RLQ"]), f(r["D"]) + " " + ci(r, "D"), "$<$0.001" if p < .001 else f"{p:.2g}" if p < .1 else f"{p:.2f}"])
table("excess", "Excess over the reference in ROUGE-L before and after the attacks, and its change $D$ when FP4 quantization follows relearning, with 95\\% interval. $p$: sign-flip test of $D$, Holm-corrected over the eight checkpoints", (1.9, 1.4, 1.4, 1.6, 3.6, 1.1), ["", "$E$(None)", "$E$(RL)", "$E$(RL$\\rightarrow$Q)", "$D$", "$p$"], b)
P = a.CFG["unlearn_prefix"] + a.CFG["candidates"]["NPO"][0]
for l, n in N + [("Supplementary", P)]:
    for k in ("rouge", "prob"):
        c = lambda n: A(n, "RL", "author_" + k) - A(n, "none", "author_" + k); d = c(n) - c(R); ph[f"{l}/{k}"] = [float(d.mean())] + [float(x) for x in a.bca(d)] + [float(c(n).mean())] + [float(x) for x in a.bca(c(n))]
c = lambda k: A(R, "RL", "author_" + k) - A(R, "none", "author_" + k)
for k in ("rouge", "prob"): ph["theta_r/" + k] = [None] * 3 + [float(c(k).mean())] + [float(x) for x in a.bca(c(k))]
Path(__file__).with_name("posthoc.json").write_text(json.dumps(ph, indent=1)); [print(k, [None if x is None else round(x, 3) for x in v]) for k, v in ph.items()]
