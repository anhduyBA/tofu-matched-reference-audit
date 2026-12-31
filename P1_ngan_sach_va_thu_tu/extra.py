"""Update budget and reverse order (PROTOCOL.md). Usage: python extra.py {lock|run}. Uses experiments_E1_E3/run.py unchanged; finished scores are skipped."""
import os,sys,json,hashlib,time
from pathlib import Path
P=Path(__file__).resolve().parent; H=Path(os.environ.get('E13_ROOT') or P); os.environ['E13_ROOT']=str(H); E=P.parent/'experiments_E1_E3'; sys.path.insert(0,str(E))
import run
C=run.CFG; BASE=dict(C['relearn']); MODELS=[C['theta_ref'],C['theta_o']]+C['models']
ARMS=[(a,s) for b in C['budgets'] for s in C['budget_seeds'] for a in (b,b+'-fp4')]+[('Q-RL',s) for s in C['reverse_seeds']]
class QBase:
    """A run.Net whose base weights are always FP4 first; the LoRA delta is added afterwards and is not quantized."""
    def __init__(self,net): self.net,self.m,self.tk=net,net.m,net.tk
    def set_weights(self,lora=None,quant=None,raw=False):
        assert quant is None; b=self.net.set_weights(None,'fp4')
        if lora:
            W=dict(self.m.named_parameters()); sc=C['relearn']['alpha']/C['relearn']['rank']
            with run.torch.no_grad():
                for k,(A,B) in lora.items(): w=W[k]; w.data=(w.float()+sc*(B.to(run.DEV)@A.to(run.DEV))).to(w.dtype)
        return b
def hashes(): return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve(),P/'analyze_extra.py',P/'PROTOCOL.md',E/'run.py')}
def one(n,D):
    done=lambda a,s:run.path(n,a,s).exists()
    if all(done(a,s) for a,s in ARMS): return
    t=time.time(); net=run.load(n)
    try:
        for s in C['reverse_seeds']:
            if done('Q-RL',s): continue
            q=QBase(net); lora,loss=run.relearn(q,D[2],s); run.evaluate(q,n,'Q-RL',s,D,lora=lora,extra={'train_loss':loss})
        for b,v in C['budgets'].items():
            for s in C['budget_seeds']:
                if done(b,s) and done(b+'-fp4',s): continue
                C['relearn'].update(v)
                try: lora,loss=run.relearn(net,D[2],s)
                finally: C['relearn'].update(BASE)
                x=dict(train_loss=loss,budget=v); run.evaluate(net,n,b,s,D,lora=lora,extra=x); run.evaluate(net,n,b+'-fp4',s,D,quant='fp4',lora=lora,extra=x)
    finally: del net; run.gc_collect()
    run.drop(n); print(f'done {n} {time.time()-t:.0f}s',flush=True)
def lock():
    if run.LOCK.exists(): raise SystemExit('Already locked.')
    o=json.loads((E/'lock.json').read_text()); need=[C['hub_prefix']+n for n in MODELS]+[C['dataset']]
    run.LOCK.write_text(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),config_sha256=run.sha(),files=hashes(),versions=o['versions'],sha={k:o['sha'][k] for k in need}),indent=1)); print('locked',len(MODELS),'models',len(ARMS),'arms each')
def main():
    run.check_lock(); L=json.loads(run.LOCK.read_text())
    if L['files']!=hashes(): raise SystemExit('A locked file changed.')
    D=run.data()
    for n in MODELS: one(n,D)
    print('all done')
if __name__=='__main__':
    if run.DEV=='cuda': run.torch.cuda.set_per_process_memory_fraction(.78)
    {'lock':lock,'run':main}[sys.argv[1]]()
