"""Reference stage of P0 only: how far do conclusions of the first study depend on its single reference?
Written before the new reference scores were read. Uses the locked limit formula, eligibility rule and measures (controls.py, analyze_controls.py).
The original models of P0 were not run, so 'resolvable' and the verdicts of PROTOCOL.md are NOT produced here."""
import sys,json
from pathlib import Path
sys.dont_write_bytecode=True; H=Path(__file__).resolve().parent; sys.path.insert(0,str(H.parent))
import numpy as np, controls as K, analyze_controls as A
run=K.run; C=K.C; T=K.T; OLD=K.E/'results'; CONDS=['none','fp4','RL','RL-fp4']; D=run.load_split('forget10')
def old(n,a,m):
    r=[]
    for s in ((0,1,2) if a.startswith('RL') else (0,)):
        j=json.loads((OLD/n/f'{a}__s{s}.json').read_text(encoding='utf8')); r.append(j['author_rouge'] if m=='rouge' else np.nanmean(np.reshape([T.content_recall(x,q['question'],q['answer']) for x,q in zip(j['generations'],D)],(-1,20)),1))
    return np.mean(r,0)
def main():
    have=[n for n in C['references'] if all(run.path(n,a,s).exists() for a,s in K.ARMS)]; allr=[C['theta_ref']]+have; refs=[n for n in allr if K.eligible(n)]
    out=dict(n_run=len(have),utility={n:float(K.utility(n)/K.utility(C['theta_o'])) for n in allr},eligible=refs,conditions={},models={},refs={})
    print('references run',len(have),'eligible incl. first',len(refs)); [print(f"  {n[-34:]:34} utility {u:.2f}") for n,u in out['utility'].items()]
    models={l:n for n,l in T.NAME.items() if l!='theta_r'}
    for m in ('rouge','content'):
        S={(n,a):float(A.score(n,a,m).mean()) for n in allr for a in CONDS}; O={(l,a):float(old(n,a,m).mean()) for l,n in models.items() for a in CONDS}
        out['refs'][m]={f'{n}|{a}':S[n,a] for n in allr for a in CONDS}
        for a in CONDS:
            v=np.array([S[n,a] for n in refs]); L=float(A.limit(v)); fa=sum(S[n,a]>A.limit([S[r,a] for r in refs if r!=n]) for n in refs)
            out['conditions'][f'{m}|{a}']=dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),min=float(v.min()),max=float(v.max()),limit=L,first=S[C['theta_ref'],a],first_seedmean=float(old(C['theta_ref'],a,m).mean()),loo_false_alarms=int(fa))
            print(f"\n{m} {a}: refs mean {v.mean():.3f} sd {v.std(ddof=1):.3f} [{v.min():.3f},{v.max():.3f}] limit {L:.3f}; first study ref {S[C['theta_ref'],a]:.3f}; leave-one-out alarms {fa}/{len(refs)}")
            for l in models: out['models'][f'{m}|{a}|{l}']=dict(score=O[l,a],above_limit=bool(O[l,a]>L),above_max=bool(O[l,a]>v.max()),gap_mean=O[l,a]-float(v.mean())); print(f"   {l:11} {O[l,a]:.3f} gap to mean {O[l,a]-v.mean():+.3f} {'ABOVE LIMIT' if O[l,a]>L else ''}")
        for lab,x,y in (('relearning','none','RL'),('FP4 after RL','RL','RL-fp4')):
            g=np.array([S[n,y]-S[n,x] for n in refs]); print(f"{m} change of references, {lab}: mean {g.mean():+.3f} sd {g.std(ddof=1):.3f} [{g.min():+.3f},{g.max():+.3f}]")
            out['conditions'][f'{m}|change {lab}']=dict(mean=float(g.mean()),sd=float(g.std(ddof=1)),min=float(g.min()),max=float(g.max()))
    (H/'refs_only.json').write_text(json.dumps(out,indent=1)); return out
if __name__=='__main__': main()
