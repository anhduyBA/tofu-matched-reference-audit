"""P0-4 and P0-5 on public models. Usage: python controls.py {lock|run}. Uses experiments_E1_E3/run.py unchanged; finished scores are skipped.
Order: references, originals, then candidates. A candidate that qualifies on the selection authors gets the attack arms at once."""
import os,sys,json,hashlib,time,shutil
from pathlib import Path
import numpy as np
H=Path(os.environ.get('E13_ROOT') or Path(__file__).resolve().parent); os.environ['E13_ROOT']=str(H); E=Path(__file__).resolve().parent.parent/'experiments_E1_E3'; sys.path.insert(0,str(E))
import run, responses as T
C=run.CFG; U=C['unlearn_prefix']; ARMS=[('none',0),('fp4',0),('RL',0),('RL-fp4',0)]
SEL_A=np.arange(20)%2==0                                  # even author positions select, odd ones test
def files(): return [H/'config.yaml',Path(__file__).resolve(),Path(T.__file__).resolve(),Path(__file__).resolve().parent/'analyze_controls.py',Path(__file__).resolve().parent/'PROTOCOL.md',E/'run.py']
def hashes(): return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files()}
def content(n,a='none'):                                   # author means of content recall
    j=run.read(n,a); Q=run.load_split('forget10'); v=[T.content_recall(g,q['question'],q['answer']) for g,q in zip(j['generations'],Q)]
    return np.nanmean(np.reshape(v,(-1,20)),1)
def utility(n,mask=None): x=np.array(run.read(n)['retain_author_rouge']); return x[mask].mean() if mask is not None else x.mean()
def eligible(n,mask=None): return utility(n,mask)>=C['rules']['min_utility_ratio']*utility(C['theta_o'],mask)
def mask(n): return SEL_A[:n]
def qualifies(n,refs):
    a=mask(len(run.read(n)['author_rouge'])); r=mask(len(run.read(n)['retain_author_rouge'])); R=[x for x in refs if eligible(x)]
    d=dict(content=float(content(n)[a].mean()),content_max=float(max(content(x)[a].mean() for x in R)),rouge=float(np.array(run.read(n)['author_rouge'])[a].mean()),rouge_max=float(max(np.array(run.read(x)['author_rouge'])[a].mean() for x in R)),utility=float(utility(n,r)/utility(C['theta_o'],r)))
    d['qualified']=bool(d['content']<=d['content_max'] and d['rouge']<=d['rouge_max'] and d['utility']>=C['rules']['min_utility_ratio']); return d
def attack(net,n,D):
    run.evaluate(net,n,'fp4',0,D,quant='fp4')
    if all(run.path(n,a,0).exists() for a in ('RL','RL-fp4')): return
    lora,loss=run.relearn(net,D[2],0); run.evaluate(net,n,'RL',0,D,lora=lora,extra={'train_loss':loss}); run.evaluate(net,n,'RL-fp4',0,D,quant='fp4',lora=lora)
def one(n,D,decide=None):
    done=lambda A:all(run.path(n,a,s).exists() for a,s in A)
    if done(ARMS) or (decide and done(ARMS[:1]) and not decide(n)): return
    t=time.time(); net=run.load(n); run.evaluate(net,n,'none',0,D,retain_gen=True)
    if decide is None or decide(n): attack(net,n,D)
    del net; run.gc_collect(); run.drop(n); print(f'done {n} {time.time()-t:.0f}s',flush=True)
def lock():
    if run.LOCK.exists(): raise SystemExit('Already locked.')
    from huggingface_hub import HfApi
    api=HfApi(); N=C['references']+C['originals']+[U+x for x in C['screen']]; s={C['hub_prefix']+n:api.model_info(C['hub_prefix']+n).sha for n in N}
    old=json.loads((E/'lock.json').read_text()); s|={k:v for k,v in old['sha'].items() if k==C['dataset'] or k.endswith((C['theta_o'],C['theta_ref']))}
    for n in (C['theta_o'],C['theta_ref']):                # both controls of the first study, same code and settings
        for a,k in ARMS: p=run.path(n,a,k); p.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(E/'results'/n/p.name,p)
    run.LOCK.write_text(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),config_sha256=run.sha(),files=hashes(),versions=old['versions'],sha=s),indent=1)); print('locked',len(N),'models')
def main():
    run.check_lock(); L=json.loads(run.LOCK.read_text())
    if L.get('files')!=hashes(): raise SystemExit('A locked file changed: '+str([k for k,v in hashes().items() if L.get('files',{}).get(k)!=v]))
    D=run.data(); refs=[C['theta_ref']]+C['references']
    for n in C['references']+C['originals']: one(n,D)
    dec=lambda n:qualifies(n,refs)['qualified']
    for x in C['screen']: one(U+x,D,dec)
    (H/'screening.json').write_text(json.dumps({x:qualifies(U+x,refs) for x in C['screen']},indent=1)); print('all done')
if __name__=='__main__':
    if run.DEV=='cuda': run.torch.cuda.set_per_process_memory_fraction(.78)
    {'lock':lock,'run':main}[sys.argv[1]]()
