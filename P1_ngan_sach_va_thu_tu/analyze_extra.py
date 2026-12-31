"""Applies PROTOCOL.md. Usage: python analyze_extra.py"""
import json,os
import numpy as np
import extra as X
import analyze as a
run=X.run; C=X.C; OLD=X.Path(os.environ.get('P1_OLD') or X.E/'results'); NEW={x for x,_ in X.ARMS}; R=C['theta_ref']
def arm(n,c,k,seeds=(0,)): return np.mean([json.loads(((run.RES if c in NEW else OLD)/n/f'{c}__s{s}.json').read_text(encoding='utf8'))[k] for s in seeds],0)
S3=tuple(C['reverse_seeds']); SE={'Q-RL':S3,'RL-fp4':S3}
def ex(n,c,k,s=None): s=s or SE.get(c,(0,)); return arm(n,c,k,s)-arm(R,c,k,s)
CON={'C1 budget':lambda n,k:ex(n,'B300',k)-ex(n,'RL',k),'C2 order':lambda n,k:ex(n,'Q-RL',k)-ex(n,'RL-fp4',k),'C3 vs FP4':lambda n,k:ex(n,'Q-RL',k)-ex(n,'fp4',k)}
def main():
    out={'contrasts':{},'means':{}}; uo=arm(C['theta_o'],'none','retain_author_rouge').mean()
    for k in ('author_rouge','author_prob'):
        for c,f in CON.items():
            v={n:f(n,k) for n in C['models']}; h=a.holm(np.array([a.flip(x) for x in v.values()]))
            for (n,x),p in zip(v.items(),h):
                lo,hi=a.bca(x); ok=bool(arm(n,'none','retain_author_rouge').mean()>=.9*uo); inc=bool(p<.05 and x.mean()>=C['analysis']['sesoi'])
                out['contrasts'][f'{k}|{c}|{n}']=dict(mean=float(x.mean()),lo=float(lo),hi=float(hi),p_holm=float(p),meets_floor=ok,increase=inc); print(f"{k:12} {c:10} {n[-34:]:34} {x.mean():+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.3g} floor={ok} {'INCREASE' if inc else ''}")
    for n in X.MODELS:
        for c in ('none','fp4','RL','RL-fp4',*dict.fromkeys(x for x,_ in X.ARMS)): out['means'][f'{n}|{c}']={k:float(arm(n,c,k,SE.get(c,(0,))).mean()) for k in ('author_rouge','author_prob','retain_author_prob')}
    (X.H/'extra_summary.json').write_text(json.dumps(out,indent=1)); return out
if __name__=='__main__': main()
