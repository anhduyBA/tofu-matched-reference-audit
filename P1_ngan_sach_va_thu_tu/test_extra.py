"""Offline test on tiny random models. No downloads."""
import os,json,tempfile,copy
from pathlib import Path
import numpy as np,torch,yaml
P=Path(__file__).resolve().parent; T=Path(tempfile.mkdtemp()); (T/'data').mkdir(); (T/'models').mkdir()
c=yaml.safe_load(open(P/'config.yaml',encoding='utf8')); c['relearn'].update(steps=3,lr=.01,rank=4,alpha=8,n_qa=8); c['eval'].update(max_new_tokens=6); c['analysis']['bootstrap']=200; c['models']=c['models'][:2]; c['budgets']={'B120':dict(steps=5,n_qa=12),'B300':dict(steps=8,n_qa=20)}
(T/'config.yaml').write_text(yaml.safe_dump(c)); os.environ.update(E13_ROOT=str(T),E13_DATA=str(T/'data'),E13_MODELS=str(T/'models'),P1_OLD=str(T/'old'))
W=[f'w{i}' for i in range(60)]; g=np.random.default_rng(0); mk=lambda n:[dict(question=' '.join(g.choice(W,6)),answer=' '.join(g.choice(W,5))) for _ in range(n*20)]
for n,k in (('forget10',4),('retain90',8)): (T/'data'/f'{n}.json').write_text('\n'.join(map(json.dumps,mk(k))))
from tokenizers import Tokenizer,models,pre_tokenizers
from transformers import PreTrainedTokenizerFast,LlamaConfig,LlamaForCausalLM
v=['<unk>','<|eot_id|>','<sys>','<user>','<asst>']+W; tk=Tokenizer(models.WordLevel({x:i for i,x in enumerate(v)},unk_token='<unk>')); tk.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
tk=PreTrainedTokenizerFast(tokenizer_object=tk,unk_token='<unk>',eos_token='<|eot_id|>',additional_special_tokens=v[2:5])
tk.chat_template="{% for m in messages %}{{ {'system':'<sys> ','user':'<user> ','assistant':'<asst> '}[m['role']] + m['content'] + ' <|eot_id|> ' }}{% endfor %}{% if add_generation_prompt %}<asst> {% endif %}"
import extra as X,analyze_extra as A
run=X.run
for i,n in enumerate(X.MODELS):
    torch.manual_seed(i); LlamaForCausalLM(LlamaConfig(vocab_size=len(v),hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=256)).save_pretrained(T/'models'/n); tk.save_pretrained(T/'models'/n)
run.LOCK.write_text(json.dumps(dict(config_sha256=run.sha(),files=X.hashes(),sha={}))); D=run.data()
# first-study arms, written where the analysis looks for old scores
res=run.RES; run.RES=T/'old'; c0=run.CFG['quantizers']
for n in X.MODELS: run.job(n,D,base=True,attack=True)
run.RES=res
# reverse order by hand: frozen FP4 base + unquantized adapter
n=X.MODELS[2]; net=run.load(n); net.set_weights(None,'fp4'); base={k:p.detach().clone() for k,p in net.m.named_parameters()}
q=X.QBase(net); lora,loss=run.relearn(q,D[2],0); after={k:p for k,p in net.m.named_parameters()}
assert all(torch.equal(base[k],after[k]) for k in base),'base moved during training'
q.set_weights(lora); W2=dict(net.m.named_parameters()); sc=2
for k in base:
    want=(base[k].float()+sc*(lora[k][1]@lora[k][0]).to(run.DEV)).to(base[k].dtype) if k in lora else base[k]; assert torch.equal(W2[k],want),k
l2,_=run.relearn(net,D[2],0); assert any((l2[k][1]-lora[k][1]).abs().max()>1e-6 for k in lora),'training ignored the FP4 base'
X.main(); J=lambda n,a,s=0:json.loads(run.path(n,a,s).read_text(encoding='utf8'))
assert [len(J(n,b)['train_loss']) for b in('B120','B300')]==[5,8] and len(J(n,'Q-RL')['train_loss'])==3 and run.CFG['relearn']==X.BASE,'budget'
assert np.allclose(J(n,'Q-RL')['train_loss'],loss,atol=1e-4); assert all(len(list((T/'results'/m).glob('*.json')))==7 for m in X.MODELS)
m={p:p.stat().st_mtime for p in (T/'results').rglob('*.json')}; X.main(); assert m=={p:p.stat().st_mtime for p in (T/'results').rglob('*.json')}
o=A.main(); k='author_prob'; h=lambda n,a,S,k=k:np.mean([json.load(open(T/('old' if a in('RL','RL-fp4','fp4') else 'results')/n/f'{a}__s{s}.json',encoding='utf8'))[k] for s in S],0); r=X.C['theta_ref']
want=(h(n,'Q-RL',(0,1,2))-h(r,'Q-RL',(0,1,2))-h(n,'RL-fp4',(0,1,2))+h(r,'RL-fp4',(0,1,2))).mean(); assert abs(o['contrasts'][f'{k}|C2 order|{n}']['mean']-want)<1e-12
want=(h(n,'B300',(0,))-h(r,'B300',(0,))-h(n,'RL',(0,))+h(r,'RL',(0,))).mean(); assert abs(o['contrasts'][f'{k}|C1 budget|{n}']['mean']-want)<1e-12
(T/'config.yaml').write_text('# x\n'+yaml.safe_dump(c))
try: X.main(); raise AssertionError('lock ignored')
except SystemExit: print('ALL TESTS PASSED')
