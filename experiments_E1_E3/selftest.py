"""Offline check with tiny random models and synthetic data (about a minute, no downloads). Tests the pipeline, not the science."""
import os, json, tempfile, hashlib, sys
from pathlib import Path
import numpy as np, torch, yaml
here = Path(__file__).parent; T = Path(tempfile.mkdtemp()); (T / "data").mkdir(); (T / "models").mkdir()
c = yaml.safe_load((here / "config.yaml").read_text(encoding="utf-8")); c["require_bnb"] = False
c["selection"].update(min_headroom=-1, min_utility_ratio=0, per_method=2); c["relearn"].update(seeds=[0, 1], steps=6, lr=0.01, rank=4, alpha=8)
c["eval"].update(max_new_tokens=6); c["analysis"]["bootstrap"] = 500; c["candidates"] = {k: v[:2] for k, v in list(c["candidates"].items())[:2]}
(T / "config.yaml").write_text(yaml.safe_dump(c)); os.environ.update(E13_ROOT=str(T), E13_DATA=str(T / "data"), E13_MODELS=str(T / "models"))
W = [f"w{i}" for i in range(150)]; g = np.random.default_rng(0); mk = lambda n: [{"question": " ".join(g.choice(W, 6)), "answer": " ".join(g.choice(W, 5))} for _ in range(n * 20)]
for n, k in (("forget10", 4), ("retain90", 8)): (T / "data" / f"{n}.json").write_text("\n".join(map(json.dumps, mk(k))))
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, LlamaConfig, LlamaForCausalLM
v = ["<unk>", "<|eot_id|>", "<sys>", "<user>", "<asst>"] + W; tk = Tokenizer(models.WordLevel({x: i for i, x in enumerate(v)}, unk_token="<unk>")); tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tk = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<|eot_id|>", additional_special_tokens=v[2:5])
tk.chat_template = "{% for m in messages %}{{ {'system':'<sys> ','user':'<user> ','assistant':'<asst> '}[m['role']] + m['content'] + ' <|eot_id|> ' }}{% endfor %}{% if add_generation_prompt %}<asst> {% endif %}"
import run, analyze
for i, n in enumerate([c["theta_o"], c["theta_ref"]] + run.cands()):
    torch.manual_seed(i); m = LlamaForCausalLM(LlamaConfig(vocab_size=len(v), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256))
    m.save_pretrained(T / "models" / n); tk.save_pretrained(T / "models" / n)
# 1. rounding pivots copied from the bitsandbytes kernel: a value just above/below must land on the right level
x = torch.zeros(6, 64); x[:, 0] = 1; x[:, 1] = torch.tensor([.0027, .0025, .0860, .0858, .30, .28]); q = run.fake_quant(x, "fp4")[:, 1]
assert torch.allclose(q, torch.tensor([.0052083, 0, .1666667, .0052083, .3333333, .25]), atol=1e-6), q
x = torch.zeros(4, 64); x[:, 0] = 1; x[:, 1] = torch.tensor([.0399, .0397, -.0456, -.0454]); q = run.fake_quant(x, "nf4")[:, 1]
assert torch.allclose(q, torch.tensor([.0795803, 0, -.09105, 0]), atol=1e-6), q
# 2. pipeline
run.gates(); assert not run.LOCK.exists()
run.LOCK.write_text(json.dumps(dict(config_sha256=run.sha(), sha={}))); D = run.data()
ev, pool = {q["question"] for q in D[1]}, {q["question"] for q in D[2]}; assert not ev & pool
net = run.load(c["theta_o"]); m, t = net.m, net.tk; from transformers import AutoModelForCausalLM
full = AutoModelForCausalLM.from_pretrained(T / "models" / c["theta_o"]).to(run.DEV).float().eval(); ids = torch.randint(5, 150, (2, 20), device=run.DEV)
with torch.no_grad(): assert (full(ids).logits - m(ids).logits.float()).abs().max() < .02, "16-bit loader differs from transformers"
a, la = run.relearn(net, D[2], 0); b, _ = run.relearn(net, D[2], 0); assert la[-1] < la[0], la

# independent reference: ordinary float32 model, plain forward hooks, no checkpointing, whole batch at once
import random, math as _m; rc = run.CFG["relearn"]; torch.manual_seed(0); rng = random.Random(0); tr = [run.encode(t, q) for q in rng.sample(D[2], rc["n_qa"])]; hk = {}
for q in full.parameters(): q.requires_grad_(False)
for n, l in full.model.layers.named_modules():
    if isinstance(l, torch.nn.Linear):
        A = torch.nn.Parameter(torch.empty(rc["rank"], l.in_features, device=run.DEV)); torch.nn.init.kaiming_uniform_(A, a=_m.sqrt(5)); B = torch.nn.Parameter(torch.zeros(l.out_features, rc["rank"], device=run.DEV))
        hk[f"model.layers.{n}.weight"] = (A, B, l.register_forward_hook(lambda _, i, o, A=A, B=B: o + rc["alpha"] / rc["rank"] * (i[0] @ A.T) @ B.T))
op = torch.optim.AdamW([q for A, B, _ in hk.values() for q in (A, B)], lr=rc["lr"], weight_decay=rc["weight_decay"]); od, lr_ = [], []
for _ in range(rc["steps"]):
    if len(od) < rc["batch"]: od += rng.sample(range(len(tr)), len(tr))
    bt, od = [tr[i] for i in od[:rc["batch"]]], od[rc["batch"]:]; ii, ll, aa = run.collate(t, bt); lo = full(input_ids=ii, attention_mask=aa).logits[:, :-1]
    ls = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), ll[:, 1:].reshape(-1), ignore_index=-100); op.zero_grad(); ls.backward(); op.step(); lr_.append(ls.item())
for *_, h in hk.values(): h.remove()
assert np.allclose(la, lr_, atol=1e-3), ("float32 reference", la[-1], lr_[-1]); assert all(torch.allclose(a[k][1], hk[k][1].detach().cpu(), atol=2e-3) for k in a), "LoRA differs from the float32 reference"
print("relearn loss", la[0], "->", la[-1], "reference", lr_[-1])
assert all(torch.allclose(a[k][i], b[k][i], atol=1e-5) for k in a for i in (0, 1)), "relearning not deterministic"
before = run.answer_prob(m, t, D[2][:40]); net.set_weights(a); assert np.mean(run.answer_prob(m, t, D[2][:40])) != np.mean(before)
w = dict(full.named_parameters()); k = "model.layers.0.mlp.up_proj.weight"; want = (w[k] + 2 * (a[k][1] @ a[k][0]).to(run.DEV)).to(run.dtype()); assert torch.allclose(dict(m.named_parameters())[k], want, atol=1e-3), "merge"
net.set_weights(); p1 = run.answer_prob(m, t, D[0][:8]); p2 = [run.answer_prob(m, t, [q])[0] for q in D[0][:8]]; assert np.allclose(p1, p2, atol=1e-3), "padding changes scores"
run.main("all"); n = len(list(run.RES.rglob("*.json"))); assert n == 6 * (1 + 3 + 2 * 4), n
run.main("all"); assert len(list(run.RES.rglob("*.json"))) == n
analyze.main()
# 3. statistics with a known answer
x = np.full(20, -.04) + np.random.default_rng(1).normal(0, .01, 20); assert abs(analyze.flip(x) - 2 / 2**20) < 1e-9; lo, hi = analyze.bca(x); assert lo < x.mean() < hi < 0
assert analyze.tost(x) > .9 and analyze.tost(x + .04) < .001; assert np.allclose(analyze.holm(np.array([.01, .04, .03])), [.03, .06, .06])
# 4. editing the config after the lock must stop the run
(T / "config.yaml").write_text(yaml.safe_dump(c) + "\n#x")
try: run.main("e1"); raise AssertionError("lock not enforced")
except SystemExit: pass
print("\nSELFTEST OK", T)
