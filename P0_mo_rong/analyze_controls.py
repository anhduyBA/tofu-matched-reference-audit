"""Applies PROTOCOL.md to results/. Usage: python analyze_controls.py"""
import json
import numpy as np
from scipy import stats
import controls as K
C=K.C; run=K.run; Z=C['rules']; CONDS=['none','RL','fp4','RL-fp4']; ME=['content','rouge']; TEST=~K.SEL_A
def score(n,a,m): return K.content(n,a) if m=='content' else np.array(run.read(n,a)['author_rouge'])
def limit(v): v=np.asarray(v,float); n=len(v); return v.mean()+stats.t.ppf(Z['limit_level'],n-1)*v.std(ddof=1)*(1+1/n)**.5   # one-sided limit for one new reference
def low(x): b=np.random.default_rng(0).choice(x,(Z['bootstrap'],len(x))).mean(1); return np.quantile(b,.025)
def validate(X,refs,origs):                                 # X[name] = author scores in one condition
    M={n:X[n].mean() for n in refs+origs}; fa=[n for n in refs if M[n]>limit([M[r] for r in refs if r!=n])]
    L=limit([M[r] for r in refs]); hit=[n for n in origs if M[n]>L]; R=np.mean([M[r] for r in refs]); O=np.mean([M[o] for o in origs])
    r0=refs[0]; one=[n for n in refs[1:] if low(X[n]-X[r0])>0]    # usual practice: one reference, author interval above zero
    sens=len(hit)/len(origs); return dict(ref_mean=R,ref_sd=float(np.std([M[r] for r in refs],ddof=1)),ref_min=min(M[r] for r in refs),ref_max=max(M[r] for r in refs),limit=L,orig_mean=O,orig_min=min(M[o] for o in origs),sensitivity=sens,false_alarms=len(fa),single_ref_false_alarms=len(one),n_refs=len(refs),n_origs=len(origs),resolvable=bool(sens>=Z['min_sensitivity'] and len(fa)<=Z['max_false_alarms']))
def verdict(s,v): return 'inconclusive' if not v['resolvable'] else 'above references' if s>v['limit'] else 'within references'
def main():
    refs=[n for n in [C['theta_ref']]+C['references'] if K.eligible(n)]; origs=[n for n in [C['theta_o']]+C['originals'] if K.eligible(n)]; out=dict(eligible_refs=refs,eligible_originals=origs,validation={},models={})
    print('eligible references',len(refs),'originals',len(origs))
    for m in ME:
        for a in CONDS:
            X={n:score(n,a,m) for n in refs+origs}; v=out['validation'][f'{m}|{a}']=validate(X,refs,origs)
            print(f"{m:8}{a:7} refs {v['ref_mean']:.3f} sd {v['ref_sd']:.3f} [{v['ref_min']:.3f},{v['ref_max']:.3f}] limit {v['limit']:.3f} | originals {v['orig_mean']:.3f} min {v['orig_min']:.3f} | detected {v['sensitivity']:.0%} false alarms {v['false_alarms']}/{v['n_refs']} (single ref {v['single_ref_false_alarms']}/{v['n_refs']-1}) {'RESOLVABLE' if v['resolvable'] else 'not resolvable'}")
    V=out['validation']; better=all(V[f'content|{a}']['sensitivity']>=V[f'rouge|{a}']['sensitivity'] and V[f'content|{a}']['false_alarms']<=Z['max_false_alarms'] for a in CONDS); out['adopted']='content' if better else 'rouge'; print('adopted measure:',out['adopted'])
    old=K.E/'results'; T=K.T; D=run.load_split('forget10')
    def add(label,get,idx):
        for m in ME:
            for a in CONDS:
                v=V[f'{m}|{a}']; 
                if idx is not None: X={n:score(n,a,m)[idx] for n in refs+origs}; v=validate(X,refs,origs)
                s=float(get(a,m)[idx].mean() if idx is not None else get(a,m).mean()); out['models'][f'{label}|{m}|{a}']=dict(score=s,position=(s-v['ref_mean'])/(v['orig_mean']-v['ref_mean']),limit=v['limit'],verdict=verdict(s,v))
    def oldget(n):
        def g(a,m):
            r=[]
            for s in ((0,1,2) if a.startswith('RL') else (0,)):
                j=json.loads((old/n/f'{a}__s{s}.json').read_text(encoding='utf-8')); r.append(np.array(j['author_rouge']) if m=='rouge' else np.nanmean(np.reshape([T.content_recall(x,q['question'],q['answer']) for x,q in zip(j['generations'],D)],(-1,20)),1))
            return np.mean(r,0)
        return g
    for n,l in T.NAME.items():
        if not l.startswith('theta') and (old/n).exists() and '__skip_old__' not in C: add(l,oldget(n),None)
    for x in C['screen']:                                    # qualified candidates: test authors only
        n=K.U+x
        if all(run.path(n,a,s).exists() for a,s in K.ARMS): add(x,lambda a,m,n=n:score(n,a,m),np.flatnonzero(TEST[:len(run.read(n)['author_rouge'])]))
    for k,v in out['models'].items(): print(f"{k:60} {v['score']:.3f} position {v['position']:+.2f} {v['verdict']}")
    (K.H/'controls_summary.json').write_text(json.dumps(out,indent=1)); return out
if __name__=='__main__': main()
