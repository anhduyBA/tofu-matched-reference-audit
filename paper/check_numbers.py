"""Checks every measured number stated in the paper against the result files. Usage: python check_numbers.py"""
import json, sys, re
from pathlib import Path
sys.argv = sys.argv[:1]; H = Path(__file__).parent
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()): from tables import a, N, R, O, P, A, g, ph
import numpy as np
D = dict(N); m = lambda n, x, k: A(n, x, k).mean(); RO, PR, RR, RP = "author_rouge", "author_prob", "retain_author_rouge", "retain_author_prob"
bad = 0
def ok(name, got, said, d=3):
    global bad; good = all(abs(x - y) <= .5 * 10 ** -d + 1e-9 for x, y in zip(np.atleast_1d(got), np.atleast_1d(said))); bad += not good; print("ok " if good else "BAD", name, np.round(got, d + 1), said)
def true(name, c):
    global bad; bad += not c; print("ok " if c else "BAD", name)
al = {(l, q, k): g(n, q, k) for l, n in N for q in a.Q for k in ("rouge", "prob")}; f = {l: al[l, "fp4", "rouge"] for l in D}; t = lambda r, k: [r[k], r[k + "_lo"], r[k + "_hi"]]
c = json.loads(a.SEL.read_text()); allc = [a.CFG["unlearn_prefix"] + z for v in a.CFG["candidates"].values() for z in v]
true("none of 16 reaches ref and 90%", len(allc) == 16 and not any(m(n, "none", RO) <= m(R, "none", RO) and m(n, "none", RR) >= .9 * m(O, "none", RR) for n in allc))
true("forget above ref on 7 of 8", sum(m(n, "none", RO) > m(R, "none", RO) for n in D.values()) == 7); true("4 below utility", sum(m(n, "none", RR) < .9 * m(O, "none", RR) for n in D.values()) == 4)
true("no rouge gate", not any(r["gate"] == "True" for (l, q, k), r in al.items() if k == "rouge")); ok("largest rouge rise", max(r["G_Q"] for (l, q, k), r in al.items() if k == "rouge"), .009)
true("all three quantizers lower ROUGE on exactly 7", sum(all(al[l, q, "rouge"]["G_Q"] < 0 for q in a.Q) for l in D) == 7)
true("prob gates", {(l, q) for (l, q, k), r in al.items() if k == "prob" and r["gate"] == "True"} == {("NPO-2", "fp4")} | {("GradDiff-2", q) for q in a.Q})
ok("o fp4", [m(O, "none", RO), m(O, "fp4", RO)], [.790, .445]); ok("ref retain prob", [m(R, x, RP) for x in ("none", "fp4", "RL", "RL-fp4")], [.876, .508, .786, .338])
ok("ref RL", ph["theta_r/rouge"][3:] + ph["theta_r/prob"][3:], [-.014, -.024, -.007, -.056, -.062, -.050]); ok("GRL", t(f["GradDiff-2"], "G_RL") + t(f["RMU-2"], "G_RL"), [.035, .023, .052, .159, .135, .181])
print("   G_RL up:", [l for l in D if f[l]["G_RL_lo"] > 0], "down:", [l for l in D if f[l]["G_RL_hi"] < 0])
print("   DiD rouge>0:", [(l, round(ph[l + "/rouge"][0], 3)) for l in D if ph[l + "/rouge"][1] > 0], "prob>0:", [(l, round(ph[l + "/prob"][0], 3)) for l in D if ph[l + "/prob"][1] > 0])
E0 = {l: m(n, "none", RO) - m(R, "none", RO) for l, n in N}; true("E(RL)>0 on 7, same 7 before", {l for l in D if f[l]["E_RL_lo"] > 0} == {l for l in D if E0[l] > 0} and sum(v > 0 for v in E0.values()) == 7)
neg = [l for l in D if f[l]["D_hi"] < 0]; true("D falls on 6, p<.001", len(neg) == 6 and all(f[l]["p_D_holm"] < .001 for l in neg)); ok("D range", [max(f[l]["D"] for l in neg), min(f[l]["D"] for l in neg)], [-.028, -.213]); ok("D NPO-1", f["NPO-1"]["D"], .020)
pos = [l for l in D if f[l]["E_RLQ_lo"] > 0]; true("E(RLQ)>0 on 7", len(pos) == 7); ok("E(RLQ) range", [min(f[l]["E_RLQ"] for l in pos), max(f[l]["E_RLQ"] for l in pos)], [.065, .091])
ok("Delta range", [max(f[l]["Delta"] for l in D), min(f[l]["Delta"] for l in D)], [-.012, -.234]); true("Delta p<=.032", max(f[l]["p_Delta_holm"] for l in D) < .0325); print("   max Holm Delta", max(f[l]["p_Delta_holm"] for l in D))
true("D sign same for 3 quantizers on all; GD2 near 0", all(len({al[l, q, "rouge"]["D"] > 0 for q in a.Q}) == 1 for l in D) and all(abs(al["GradDiff-2", q, "rouge"]["D"]) < .01 for q in a.Q))
x = [m(n, "RL", RP) for n in D.values()]; y = [m(n, "RL-fp4", RP) for n in D.values()]; ok("retain prob", [min(x), max(x), min(y), max(y)], [.665, .859, .360, .478])
ok("loss %", [100 * f["NPO-1"]["loss_ref"], 100 * f["NPO-1"]["loss_full"], 100 * min(f[l]["loss_u"] for l in D), 100 * max(f[l]["loss_u"] for l in D)], [5.8, 35.0, .2, 36.2], 1)
ok("GD2 prob Delta", sum([t(al["GradDiff-2", q, "prob"], "Delta") for q in a.Q], []), [.041, .037, .045, .026, .023, .029, .011, .007, .015]); true("only GD2 positive", {l for (l, q, k), r in al.items() if k == "prob" and r["Delta"] > 0} == {"GradDiff-2"})
s = json.loads((H.parent / "experiments_E1_E3/supplementary.json").read_text()); r, p, nf = s["fp4/author_rouge"], s["fp4/author_prob"], s["nf4/author_rouge"]
ok("supp", [m(P, "none", RO), m(R, "none", RO)] + t(r, "G_RL") + [m(P, "none", RR), m(P, "RL", RR)] + t(r, "E_RL") + t(p, "E_RL") + [m(P, "RL", PR), m(R, "RL", PR)] + t(r, "G_Q") + [m(P, "fp4", RO), m(R, "fp4", RO)], [.129, .378, .337, .300, .370, .160, .531, .102, .087, .118, .504, .480, .527, .566, .062, .118, .097, .142, .247, .361]); ok("supp retain %", 100 * m(P, "none", RR) / m(O, "none", RR), 20, 0)
an = lambda x: a.bca(A(O, x, RO) - A(R, x, RO)); dm = lambda x: m(O, x, RO) - m(R, x, RO); seven = [l for l in D if l != "NPO-2"]; u = {l: m(D[l], "RL-fp4", RO) - m(O, "RL-fp4", RO) for l in D}; pr = {l: m(D[l], "RL-fp4", PR) for l in D}
ok("anchor gap", [dm("none"), dm("RL")], [.41, .27], 2); ok("anchor gap fp4", [dm("fp4"), *an("fp4"), dm("RL-fp4"), *an("RL-fp4")], [.085, .070, .099, .069, .059, .079]); ok("abstract gap", dm("RL-fp4"), .07, 2)
ok("theta_o prob", [m(O, "none", PR), m(O, "fp4", PR)], [.873, .504]); ok("u minus full", [min(u[l] for l in seven), max(u[l] for l in seven), u["NPO-2"]], [-.004, .021, -.172]); ok("anchor prob", [m(O, "RL-fp4", PR), m(R, "RL-fp4", PR), min(pr[l] for l in seven), max(pr[l] for l in seven), pr["NPO-2"]], [.371, .064, .359, .455, .116])
true("two prob gates are the two lowest starts, rest fall", set(sorted(D, key=lambda l: m(D[l], "none", PR))[:2]) == {"NPO-2", "GradDiff-2"} and all(al[l, q, "prob"]["G_Q"] < 0 for l in D for q in a.Q if l not in ("NPO-2", "GradDiff-2")))
true("excess mostly before on 5 of 7", sum(E0[l] > .5 * f[l]["E_RL"] for l in pos) == 5); true("ROUGE falls after RL on the four", all(f[l]["G_RL_hi"] < 0 for l in ("NPO-1", "SimNPO-1", "SimNPO-2", "GradDiff-1"))); ok("RMU-2 excess", [E0["RMU-2"], f["RMU-2"]["E_RL"]], [.108, .282])
true("GD2 prob: Q and RL each raise", al["GradDiff-2", "fp4", "prob"]["G_RL_lo"] > 0)
print("BAD:", bad)
