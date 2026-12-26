"""Stops the chain unless the anchors of the first run are reproduced (tolerance 0.01)."""
import numpy as np
from run import CFG, read
bad = 0
for n, want in [(CFG["theta_o"], .7896), (CFG["theta_ref"], .3778)]:
    got = np.mean(read(n)["author_rouge"]); ok = abs(got - want) <= .01; bad += not ok; print(f"{n}: {got:.4f}, first run {want}: {'OK' if ok else 'MISMATCH'}")
n = CFG["unlearn_prefix"] + CFG["candidates"]["NPO"][0]; print(f"{n}: {np.mean(read(n)['author_rouge']):.4f}, first run .1303 (identity of that checkpoint is inferred, so not a stop rule)")
raise SystemExit(bad)
