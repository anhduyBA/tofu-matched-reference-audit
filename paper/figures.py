"""Figures 1-2 from the measured results. 122 mm wide, 800 dpi. Usage: python figures.py  (run where numpy + matplotlib exist)"""
import json, sys, os
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = Path(__file__).parent; E = Path(os.environ.get("E13_ROOT", H.parent / "experiments_E1_E3")); sys.argv = sys.argv[:1]
import yaml; C = yaml.safe_load((E / "config.yaml").read_text(encoding="utf-8")); q = C["primary_quantizer"]; S = C["relearn"]["seeds"]
def arm(n, a, k="author_rouge"): return np.mean([json.loads((E / "results" / n / f"{a}__s{s}.json").read_text(encoding="utf-8"))[k] for s in (S if a.startswith("RL") else [0])], axis=0)
sel = [(m, z["name"], i) for m, v in json.loads((E / "selection.json").read_text()).items() for i, z in enumerate(v["selected"], 1)]
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6})
arms = ["none", q, "RL", f"RL-{q}"]; lab = ["B", "Q", "RL", "RL\n→Q"]; mm = 1 / 25.4; o, r = C["theta_o"], C["theta_ref"]
# Fig. 1: unlearned model against the reference in the same condition
f, ax = plt.subplots(2, 4, figsize=(122 * mm, 72 * mm), sharex=True, sharey=True)
for a, (m, n, i) in zip(ax.T.flat, sel):
    x = np.arange(4); a.axhline(arm(o, "none").mean(), color="#8a8a8a", lw=.7, ls=":")
    a.plot(x, [arm(r, k).mean() for k in arms], "s--", color="#666666", mfc="white", ms=4, lw=1, label="Reference $\\theta_r$")
    a.plot(x, [arm(n, k).mean() for k in arms], "o-", color="#257de0", ms=4, lw=1.3, label="Unlearned $\\theta_u$")
    a.set_title(f"{m}-{i}", fontsize=8, pad=3); a.set_xticks(x, lab); a.set_xlim(-.3, 3.3); a.set_ylim(0, .85); a.grid(axis="y", lw=.3, color="#dddddd"); a.set_axisbelow(True)
for a in ax[:, 0]: a.set_ylabel("ROUGE-L recall")
ax[0, 0].text(3.25, arm(o, "none").mean() - .055, "$\\theta_o$, baseline", ha="right", va="top", fontsize=7, color="#555555")
h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h[::-1], l[::-1], loc="lower center", bbox_to_anchor=(.5, -.015), ncol=2, frameon=False, fontsize=8); f.tight_layout(pad=.4, rect=(0, .075, 1, 1)); f.savefig(H / "fig1.png", dpi=800); plt.close(f)
# Fig. 2: change in excess for each of the 20 authors
f, a = plt.subplots(figsize=(122 * mm, 58 * mm)); rng = np.random.default_rng(0)
for j, (m, n, i) in enumerate(sel):
    d = (arm(n, arms[3]) - arm(r, arms[3])) - (arm(n, "RL") - arm(r, "RL"))
    a.plot(j + rng.uniform(-.16, .16, len(d)), d, "o", ms=3.2, mfc="#257de0", mec="white", mew=.4, alpha=.75); a.plot([j - .27, j + .27], [d.mean()] * 2, color="#191919", lw=1.6, zorder=5)
a.axhline(0, color="#666666", lw=.7, zorder=1); a.set_xticks(range(len(sel)), [f"{m}\n{i}" for m, _, i in sel]); a.set_ylabel("Gap change $D$ (ROUGE-L)"); a.grid(axis="y", lw=.3, color="#dddddd"); a.set_axisbelow(True)
f.tight_layout(pad=.4); f.savefig(H / "fig2.png", dpi=800); print("figures written")
