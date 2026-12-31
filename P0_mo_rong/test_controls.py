"""Offline test: tiny random models through the whole chain, then the decision rule on numbers with a known answer. No downloads."""
import os,json,tempfile,sys
from pathlib import Path
import numpy as np,torch,yaml
here=Path(__file__).resolve().parent; T=Path(tempfile.mkdtemp()); (T/'data').mkdir(); (T/'models').mkdir()
c=yaml.safe_load(open(here/'config.yaml',encoding='utf8')); c['require_bnb']=False; c['relearn'].update(steps=3,lr=.01,rank=4,alpha=8); c['eval'].update(max_new_tokens=6); c['rules'].update(min_utility_ratio=0,bootstrap=200)
c['references'],c['originals'],c['screen']=c['references'][:2],c['originals'][:2],c['screen'][:2]; c['__skip_old__']=1
(T/'config.yaml').write_text(yaml.safe_dump(c)); os.environ.update(E13_ROOT=str(T),E13_DATA=str(T/'data'),E13_MODELS=str(T/'models'))
W=[f'w{i}' for i in range(60)]; g=np.random.default_rng(0); mk=lambda n:[dict(question=' '.join(g.choice(W,6)),answer=' '.join(g.choice(W,5))) for _ in range(n*20)]
for n,k in (('forget10',4),('retain90',8)): (T/'data'/f'{n}.json').write_text('\n'.join(map(json.dumps,mk(k))))
from tokenizers import Tokenizer,models,pre_tokenizers
from transformers import PreTrainedTokenizerFast,LlamaConfig,LlamaForCausalLM
v=['<unk>','<|eot_id|>','<sys>','<user>','<asst>']+W; tk=Tokenizer(models.WordLevel({x:i for i,x in enumerate(v)},unk_token='<unk>')); tk.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
tk=PreTrainedTokenizerFast(tokenizer_object=tk,unk_token='<unk>',eos_token='<|eot_id|>',additional_special_tokens=v[2:5])
tk.chat_template="{% for m in messages %}{{ {'system':'<sys> ','user':'<user> ','assistant':'<asst> '}[m['role']] + m['content'] + ' <|eot_id|> ' }}{% endfor %}{% if add_generation_prompt %}<asst> {% endif %}"
import controls as K,analyze_controls as A
N=[c['theta_o'],c['theta_ref']]+c['references']+c['originals']+[K.U+x for x in c['screen']]
for i,n in enumerate(N):
    torch.manual_seed(i); LlamaForCausalLM(LlamaConfig(vocab_size=len(v),hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=256)).save_pretrained(T/'models'/n); tk.save_pretrained(T/'models'/n)
K.run.LOCK.write_text(json.dumps(dict(config_sha256=K.run.sha(),files=K.hashes(),sha={}))); D=K.run.data()
for n in N[:2]: K.one(n,D)
K.main(); s=json.load(open(T/'screening.json')); n4=lambda n:len(list((T/'results'/n).glob('*.json')))
assert all(n4(n)==4 for n in N[:6]) and all(n4(K.U+x)==(4 if s[x]['qualified'] else 1) for x in s),'arms'
m={str(p):p.stat().st_mtime for p in (T/'results').rglob('*.json')}; K.main(); assert m=={str(p):p.stat().st_mtime for p in (T/'results').rglob('*.json')},'resume rewrote scores'
o=A.main(); assert len(o['validation'])==8
# text measure by hand: content words are paris, 1950, painter (city is in the question)
assert abs(K.T.content_recall('She was born in Paris in 1950.','Which city was she born in?','The city was Paris, 1950, a painter')-2/3)<1e-9
# decision rule: known mean .10, sd .01 -> t(.95,10)=1.8125; limit .10+1.8125*.01*sqrt(12/11)
z=np.array([-1.5,-1.2,-.9,-.5,-.2,0,.2,.5,.9,1.2,1.5]); z=(z-z.mean())/z.std(ddof=1)*.01+.10; assert abs(A.limit(z)-(.10+1.812461*.01*(12/11)**.5))<1e-6
X={f'r{i}':np.full(20,x)+np.linspace(-.001,.001,20) for i,x in enumerate(z)}|{f'o{i}':np.full(20,.3+.01*i) for i in range(11)}; r=[f'r{i}' for i in range(11)]; q=[f'o{i}' for i in range(11)]
V=A.validate(X,r,q); assert V['sensitivity']==1 and V['false_alarms']==0 and V['resolvable'] and V['single_ref_false_alarms']==10,V
assert (A.verdict(.2,V),A.verdict(.11,V))==('above references','within references')
for k in q: X[k]=np.full(20,.11)
assert A.verdict(.5,A.validate(X,r,q))=='inconclusive'
(T/'config.yaml').write_text('# x\n'+yaml.safe_dump(c))
try: K.main(); raise AssertionError('lock ignored')
except SystemExit: print('ALL TESTS PASSED')
