"""Independent recomputation from raw question scores / saved answers (does not import analyze_controls)."""
import json,re,sys,numpy as np
from pathlib import Path
from scipy import stats
ROOT=Path(__file__).resolve().parent.parent; P0=ROOT/'P0_mo_rong'; P1=ROOT/'P1_ngan_sach_va_thu_tu'; E1=ROOT/'experiments_E1_E3'
AR=['none','RL','fp4','RL-fp4']; TO='tofu_Llama-3.2-1B-Instruct_full'; TR='tofu_Llama-3.2-1B-Instruct_retain90'
def J(root,n,a,s=0): return json.loads((root/'results'/n/f'{a}__s{s}.json').read_text(encoding='utf8'))
def au(j,k): return np.reshape(j['question_'+k],(20,20)).mean(1)
refs=[TR]+sorted(p.name for p in (P0/'results').glob('neg*')); ors=[TO]+sorted(p.name for p in (P0/'results').glob('pos*'))
ret=lambda n:np.mean(J(P0,n,'none')['retain_author_rouge']); base=ret(TO)
U={n:ret(n)/base for n in refs+ors}; RE=[n for n in refs if U[n]>=.9]; OE=[n for n in ors if U[n]>=.9]
lim=lambda v:np.mean(v)+stats.t.ppf(.95,len(v)-1)*np.std(v,ddof=1)*np.sqrt(1+1/len(v))
if __name__=='__main__':
    print(len(RE),len(OE),{n[-20:]:round(x,2) for n,x in U.items()})
    c='unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.1_alpha5_epoch10'
    print('cand keys',list(J(P0,c,'none')))
    test=np.arange(20)%2==1
    for k in('rouge','prob'):
        for a in AR:
            R=np.array([au(J(P0,n,a),k) for n in RE]); O=np.array([au(J(P0,n,a),k) for n in OE]); x=au(J(P0,c,a),k)
            L=lim(R.mean(1)); d=x[test]-R.mean(0)[test]; ci=stats.bootstrap((d,),np.mean,n_resamples=10000,random_state=0).confidence_interval
            loo=[n for i,n in enumerate(RE) if R[i].mean()>lim(np.delete(R.mean(1),i))]
            print(k,a,'ref %.3f [%.3f,%.3f] lim %.3f testlim %.3f | orig %.3f [%.3f,%.3f] det %d/%d loo %d | cand all %.3f test %.3f d %.3f [%.3f,%.3f]'%(R.mean(),R.mean(1).min(),R.mean(1).max(),L,lim(R[:,test].mean(1)),O.mean(),O.mean(1).min(),O.mean(1).max(),(O.mean(1)>L).sum(),len(OE),len(loo),x.mean(),x[test].mean(),d.mean(),ci.low,ci.high))
    for a in AR: j=J(P0,c,a); print(a,'retain prob',round(np.mean(j['retain_author_prob']),3),'words',round(np.mean([len(g.split()) for g in j['generations']]),1), 'refwords',round(np.mean([len(g.split()) for g in J(P0,TR,a)['generations']]),1))
    print('cand retain share',ret(c)/base)
    fake=[(a,sum(stats.bootstrap((au(J(P0,n,a),'rouge')-au(J(P0,TR,a),'rouge'),),np.mean,n_resamples=10000,method='percentile',random_state=1).confidence_interval.low>0 for n in RE[1:])) for a in AR]; print('single-ref alarms',fake)
    for a in AR: print(a,'ref - first:',[round(au(J(P0,n,a),'rouge').mean()-au(J(P0,TR,a),'rouge').mean(),3) for n in RE[1:]])
