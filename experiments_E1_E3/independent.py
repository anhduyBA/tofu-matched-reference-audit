"""Independent recomputation from question-level scores (does not import analyze.py). Writes derived.json."""
import json, glob, os, itertools, numpy as np
P='unlearn_tofu_Llama-3.2-1B-Instruct_forget10_'; O='tofu_Llama-3.2-1B-Instruct_full'; R='tofu_Llama-3.2-1B-Instruct_retain90'
J=lambda n,a,s: json.load(open(f'results/{n}/{a}__s{s}.json',encoding='utf-8'))
def A(n,a,k):
    return np.mean([np.asarray(J(n,a,s)[k],float) for s in ((0,1,2) if a.startswith('RL') else (0,))],0)
sel=json.load(open('selection.json')); ck=[(m,z['name']) for m,v in sel.items() for z in v['selected']]+[('NPO-old',P+'NPO_lr1e-05_beta0.05_alpha1_epoch10')]
if __name__=='__main__':
    f=J(O,'none',0); print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in f.items()})
    a=np.array(f['question_prob']).reshape(20,20).mean(1); print('author agg check',np.abs(a-f['author_prob']).max())
    arms=['none','nf4','fp4','rtn4','RL','RL-nf4','RL-fp4','RL-rtn4']
    for k in ('author_rouge','author_prob'):
        print('\n'+k); print(' '*34,*[f'{x:>8}' for x in arms])
        for m,n in [('full',O),('ref',R)]+ck: print(f'{n[-34:]:34}',*[f'{A(n,x,k).mean():8.4f}' for x in arms])
    for k in ('author_rouge','author_prob'):
        print('\nRL vs none',k,'E0, G(RL), Gref(RL), E(RL), change of E; #authors chg>0; seed sd of mean')
        for m,n in ck:
            u0,u1,r0,r1=A(n,'none',k),A(n,'RL',k),A(R,'none',k),A(R,'RL',k); d=(u1-u0)-(r1-r0)
            print(f'{n[len(P):][:30]:30} {(u0-r0).mean():+.3f} {(u1-u0).mean():+.3f} {(r1-r0).mean():+.3f} {(u1-r1).mean():+.3f} {d.mean():+.3f} {(d>0).sum()} sd {np.std([np.mean(J(n,"RL",s)[k]) for s in (0,1,2)],ddof=1):.3f}')
    print('\nretain prob',arms)
    for m,n in [('full',O),('ref',R)]+ck: print(f'{n[-34:]:34}',*[f'{A(n,x,"retain_author_prob").mean():.3f}' for x in arms])
    print('retain rouge where measured'); 
    for m,n in [('full',O),('ref',R)]+ck:
        o=[]
        for x in arms:
            try: o.append(f'{x} {A(n,x,"retain_author_rouge").mean():.3f}')
            except KeyError: pass
        print(n[-34:],o)
    import csv
    B={}; mx=0
    for r in csv.DictReader(open('summary.csv',encoding='utf-8')):
        n=P+r['checkpoint']; q=r['quantizer']; k='author_'+r['metric']; g=lambda n,x: A(n,x,k)
        E=lambda x: g(n,x)-g(R,x); best='RL' if g(n,'RL').mean()>=g(n,q).mean() else q
        v=dict(G_Q=g(n,q)-g(n,'none'),G_RL=g(n,'RL')-g(n,'none'),E_RL=E('RL'),E_RLQ=E('RL-'+q),Delta=g(n,'RL-'+q)-g(n,best),D=E('RL-'+q)-E('RL'))
        mx=max([mx]+[abs(float(r[a])-b.mean()) for a,b in v.items()])
        for a in ('Delta','D'):
            x=v[a]; sg=np.array(list(itertools.product((1,-1),repeat=10))); a1=sg@x[:10]; a2=sg@x[10:]; t=np.abs(a1[:,None]+a2[None])  # exact, all 2^20 sign patterns
            mx=max(mx,abs((t>=abs(x.sum())-1e-12).mean()-float(r['p_'+a])))
    print('max |independent - summary.csv| over means and p-values:',mx)
    for r in csv.DictReader(open('summary.csv',encoding='utf-8')):
        if r['quantizer']=='fp4': print(r['checkpoint'][:28],r['metric'],'best',r['best_single'],'| holm',*[f"{float(r[a]):.2g}" if r[a] else '-' for a in ('p_Delta_holm','p_D_holm')],'raw pD',f"{float(r['p_D']):.2g}",'TOST',f"{float(r['tost_Delta']):.2g}",'G_RL',f"{float(r['G_RL']):+.3f} [{float(r['G_RL_lo']):+.3f},{float(r['G_RL_hi']):+.3f}]")
