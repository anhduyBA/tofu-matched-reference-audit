"""Supplementary run, decided 2026-12-25 after selection and outside the locked plan. See SUPPLEMENTARY.md.  Usage: extra_npo.py [report]"""
import sys, json, torch
import run
NAME = run.CFG["unlearn_prefix"] + run.CFG["candidates"]["NPO"][0]; Q = run.CFG["quantizers"]
def measure():
    torch.cuda.set_per_process_memory_fraction(0.78); run.check_lock(); D = run.data(); net = run.load(NAME)
    for q in Q: run.evaluate(net, NAME, q, 0, D, quant=q)
    for s in run.CFG["relearn"]["seeds"]:
        if all(run.path(NAME, a, s).exists() for a in ["RL"] + [f"RL-{q}" for q in Q]): continue
        lora, losses = run.relearn(net, D[2], s); run.evaluate(net, NAME, "RL", s, D, lora=lora, extra={"train_loss": losses}, retain_gen=True)
        for q in Q: run.evaluate(net, NAME, f"RL-{q}", s, D, quant=q, lora=lora)
    run.drop(NAME)
def report():
    import analyze as a
    out = {f"{q}/{k}": a.row(NAME, "NPO", q, k) for q in Q for k in ("author_rouge", "author_prob")}
    for k in ("retain_author_rouge", "retain_author_prob"): out[k] = {x: float(a.arm(NAME, x, k).mean()) for x in ("none", "RL")}
    (run.ROOT / "supplementary.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))
if __name__ == "__main__": report() if sys.argv[1:] == ["report"] else (measure(), report())
