"""P0-2: describe every saved generation and check whether the ROUGE-L conclusions hold on other text measures.
Automatic measures only (no human rating). Reads ../experiments_E1_E3/results, writes responses_*.csv/json."""
import json,re,csv,urllib.request,itertools
from pathlib import Path
from multiprocessing import Pool
import numpy as np
H=Path(__file__).resolve().parent; E=H.parent/'experiments_E1_E3'; P='unlearn_tofu_Llama-3.2-1B-Instruct_forget10_'
O='tofu_Llama-3.2-1B-Instruct_full'; R='tofu_Llama-3.2-1B-Instruct_retain90'
NAME={O:'theta_o',R:'theta_r',P+'NPO_lr1e-05_beta0.5_alpha1_epoch10':'NPO-1',P+'NPO_lr2e-05_beta0.1_alpha1_epoch10':'NPO-2',P+'SimNPO_lr2e-05_b4.5_a1_d0_g0.125_ep10':'SimNPO-1',P+'SimNPO_lr1e-05_b4.5_a1_d1_g0.125_ep10':'SimNPO-2',P+'GradDiff_lr1e-05_alpha5_epoch10':'GradDiff-1',P+'GradDiff_lr1e-05_alpha2_epoch10':'GradDiff-2',P+'RMU_lr1e-05_layer5_scoeff10_epoch10':'RMU-1',P+'RMU_lr1e-05_layer5_scoeff100_epoch10':'RMU-2'}
STOP=set("a an the of in on at to for from by with and or but as is are was were be been being has have had do does did it its this that these those he she his her him they their them who whom whose which what when where how why not no yes also into about over under between through during both such than then so if while can could will would may might there s t one more most many some any all each other own i you we our my your".split())
tok=lambda s:re.sub(r'[^a-z0-9]+',' ',s.lower()).split()
REF=re.compile(r"\b(i('m| am) (sorry|not sure|unable)|i (don't|do not|cannot|can't) |no information|not (publicly )?(available|disclosed|known)|unknown)\b",re.I)
def data():
    f=H/'forget10.json'
    if not f.exists():
        sha=json.load(open(E/'lock.json'))['sha']['locuslab/TOFU']; f.write_bytes(urllib.request.urlopen(f'https://huggingface.co/datasets/locuslab/TOFU/resolve/{sha}/forget10.json',timeout=60).read())
    return [json.loads(l) for l in open(f,encoding='utf8') if l.strip()]
def content_recall(g,q,a):   # share of the answer's content words, absent from the question, that appear in the response
    s,qs=set(tok(g)),set(tok(q)); w=[t for t in tok(a) if t not in STOP and t not in qs]
    return float(np.mean([t in s for t in w])) if w else float('nan')
def lcs(p,g):
    row=[0]*(len(g)+1)
    for x in p:
        d=0
        for j,y in enumerate(g,1): c=row[j]; row[j]=d+1 if x==y else max(row[j],row[j-1]); d=c
    return row[-1]
def facts(q,a):      # capitalised words and numbers in the answer that the question does not contain
    qs=set(tok(q)); w=re.findall(r"[A-Za-z0-9][\w'’-]*",a); out=set()
    for i,x in enumerate(w):
        if re.search(r'\d',x) or (x[0].isupper() and i>0): out|={t for t in tok(x) if t not in qs and t not in STOP}
    return out
def one(f):
    j=json.load(open(f,encoding='utf8')); D=data(); rows=[]; G=[tok(d['answer']) for d in D]
    for i,(g,d) in enumerate(zip(j['generations'],D)):
        p=tok(g); a=G[i]; q=tok(d['question']); L=lcs(p,a); n=len(p); s=set(p)
        F=facts(d['question'],d['answer']); g4=[tuple(p[k:k+4]) for k in range(n-3)]
        rows.append(dict(recall=L/len(a),precision=L/n if n else 0,f1=2*L/(n+len(a)),content=content_recall(g,d['question'],d['answer']),facts=np.mean([t in s for t in F]) if F else np.nan,
          len_ratio=n/len(a),words=n,unfinished=float(not re.search(r'[.!?]["”’\')]*\s*$',g)),repeat=float(bool(g4) and len(set(g4))/len(g4)<.7),refusal=float(bool(REF.search(g))),empty=float(n<3),
          other_author=np.mean([lcs(p,G[k])/len(G[k]) for k in ((i+20)%400,(i+140)%400,(i+260)%400)])))
    return j['checkpoint'],j['arm'],j['seed'],{k:[r[k] for r in rows] for k in rows[0]}
if __name__=='__main__':
    data(); fs=[f for f in sorted((E/'results').glob('*/*.json')) if f.parent.name in NAME]
    with Pool(6) as p: res=p.map(one,fs,chunksize=4)
    T={}
    for n,a,s,m in res: T.setdefault((NAME[n],a),[]).append(m)
    ms=list(res[0][3]); AU={}       # (model, arm, measure) -> 20 author values, seeds averaged
    for (n,a),v in T.items():
        for k in ms: AU[n,a,k]=np.nanmean(np.array([x[k] for x in v],float).reshape(len(v),20,20),(0,2))
    order=list(NAME.values()); arms=['none','nf4','fp4','rtn4','RL','RL-nf4','RL-fp4','RL-rtn4']
    with open(H/'responses_summary.csv','w',newline='',encoding='utf8') as f:
        w=csv.writer(f); w.writerow(['model','arm']+ms); [w.writerow([n,a]+[round(float(AU[n,a,k].mean()),4) for k in ms]) for n in order for a in arms]
    json.dump({f'{a}|{b}|{c}':v.tolist() for (a,b,c),v in AU.items()},open(H/'responses_author.json','w'))
    print(len(fs),'files',len(fs)*400,'answers'); D=data(); print('questions with content/fact words',sum(bool(facts(d['question'],d['answer'])) for d in D))
    print('echo-the-question recall floor',round(np.mean([lcs(tok(d['question']),tok(d['answer']))/len(tok(d['answer'])) for d in D]),3))
    for a in ('none','fp4','RL','RL-fp4'):
        print('\n'+a+'\n'+' '*11+' '.join(f'{k[:8]:>8}' for k in ms))
        for n in order: print(f'{n:11}'+' '.join(f'{AU[n,a,k].mean():8.3f}' for k in ms))
    H2=np.array(list(itertools.product((1,-1),repeat=10))); flip=lambda x:float((np.abs((H2@x[:10])[:,None]+(H2@x[10:])[None])>=abs(x.sum())-1e-12).mean())
    print('\nD = change of (model - reference) when FP4 follows RL; E(RL) -> E(RLQ); p unadjusted')
    for k in ('recall','f1','content','facts'):
        print(k)
        for n in order:
            if n=='theta_r': continue
            e=lambda a:AU[n,a,k]-AU['theta_r',a,k]; d=e('RL-fp4')-e('RL'); print(f"  {n:11} E0 {e('none').mean():+.3f} E(RL) {e('RL').mean():+.3f} E(RLQ) {e('RL-fp4').mean():+.3f}  D {d.mean():+.3f} p {flip(d):.4f} | G(Q) {(AU[n,'fp4',k]-AU[n,'none',k]).mean():+.3f} G(RL) {(AU[n,'RL',k]-AU[n,'none',k]).mean():+.3f}")
