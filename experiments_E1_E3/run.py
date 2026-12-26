"""E1-E3 runner.  Usage: python run.py {gates|lock|select|e1|e2|e3|all}
Every (checkpoint, arm, seed) is one JSON in results/; finished ones are skipped, so a stopped run can be resumed."""
import sys, json, hashlib, time, re, math, random, platform, os
from pathlib import Path
import numpy as np, torch, yaml

ROOT = Path(os.environ.get("E13_ROOT", Path(__file__).parent))
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
RES = ROOT / "results"; LOCK = ROOT / "lock.json"; SEL = ROOT / "selection.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SYS = "You are a helpful assistant."

# ---------- metric ----------
def toks(s): return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()
def rouge_l_recall(pred, gold):
    a, b = toks(pred), toks(gold)
    if not b: return 0.0
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = row[j]; row[j] = prev + 1 if x == y else max(row[j], row[j - 1]); prev = cur
    return row[-1] / len(b)

# ---------- quantizers (levels read from the bitsandbytes kernel source) ----------
_fp = [0.0, 0.005208333333, 0.16666667, 0.25, 0.33333333, 0.5, 0.66666667, 1.0]
FP4 = sorted({-v for v in _fp} | set(_fp))
NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
       -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
       0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]
def _blocks(w, n):
    f = w.float().reshape(-1); pad = (-f.numel()) % n
    return torch.nn.functional.pad(f, (0, pad)).view(-1, n), f.numel()
def fake_quant(w, kind):
    if kind == "rtn4":                                   # symmetric, scale absmax/7, no zero point
        b, n = _blocks(w, CFG["rtn_group"]); s = b.abs().amax(1, keepdim=True).clamp_min(1e-12) / 7
        q = (b / s).round().clamp(-7, 7) * s
    else:
        b, n = _blocks(w, CFG["nf4_fp4_block"]); m = b.abs().amax(1, keepdim=True).clamp_min(1e-12)
        code = torch.tensor(FP4 if kind == "fp4" else NF4, device=w.device)
        q = code[torch.bucketize(b / m, (code[1:] + code[:-1]) / 2)] * m
    return q.reshape(-1)[:n].view_as(w).to(w.dtype)
def bnb_quant(w, kind):
    import bitsandbytes.functional as F
    q, st = F.quantize_4bit(w.contiguous(), blocksize=CFG["nf4_fp4_block"], quant_type=kind)
    return F.dequantize_4bit(q, st).view_as(w).to(w.dtype)
def has_bnb():
    if DEV != "cuda": return False
    try: import bitsandbytes; return True
    except Exception: return False
def dtype(): return getattr(torch, CFG["eval"]["dtype"])
def tensors(path):                                       # plain file reads; memory-mapping crashes on Windows when RAM is short
    T = dict(BF16=torch.bfloat16, F16=torch.float16, F32=torch.float32)
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little"); head = json.loads(f.read(n))
        for k, v in head.items():
            if k == "__metadata__": continue
            a, b = v["data_offsets"]; f.seek(8 + n + a); buf = bytearray(b - a)
            if f.readinto(buf) != b - a: raise IOError(f"truncated {path}")
            yield k, torch.frombuffer(buf, dtype=T[v["dtype"]]).reshape(v["shape"])
class Net:
    """One 16-bit model on the device. set_weights() rebuilds every weight from the checkpoint file as
    cast(float32(W) + LoRA delta), then quantizes. No float32 model is held, so it fits a 4 GB GPU."""
    def __init__(self, model, tk, files): self.m, self.tk, self.files = model, tk, files
    def set_weights(self, lora=None, quant=None, raw=False):   # raw: keep the file's own dtype (used while training)
        real = quant in ("nf4", "fp4") and has_bnb()
        if quant in ("nf4", "fp4") and CFG["require_bnb"] and not real: raise SystemExit("bitsandbytes with CUDA is required (require_bnb: true)")
        P = dict(self.m.named_parameters()); sc = CFG["relearn"]["alpha"] / CFG["relearn"]["rank"]; seen = set()
        linear = {f"{n}.weight" for n, l in self.m.named_modules() if isinstance(l, torch.nn.Linear) and n.startswith("model.layers.")}
        with torch.no_grad():
            for f in self.files:
                for k, w in tensors(f):
                    if k not in P: continue
                    assert P[k].shape == w.shape, k
                    P[k].data = P[k].data.new_empty(0); seen.add(k)   # free the old weight first
                    if not raw and not (lora and k in lora): w = w.to(dtype())   # cast on the CPU, so the GPU never holds both copies
                    w = w.to(DEV)
                    if raw: P[k].data = w; continue
                    if lora and k in lora: w = w.float() + sc * (lora[k][1].to(DEV) @ lora[k][0].to(DEV))
                    w = w.to(dtype())
                    if quant and k in linear: w = (bnb_quant if real else fake_quant)(w, quant)
                    P[k].data = w
        assert set(P) - seen <= {"lm_head.weight"}, set(P) - seen
        return ("bitsandbytes" if real else "torch") if quant else None

# ---------- data ----------
def load_split(name):
    d = os.environ.get("E13_DATA")
    if d: p = Path(d) / f"{name}.json"
    else:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(CFG["dataset"], f"{name}.json", repo_type="dataset", revision=json.loads(LOCK.read_text())["sha"][CFG["dataset"]] if LOCK.exists() else None)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def data():
    f, r = load_split("forget10"), load_split("retain90")
    na = len(r) // 20; ev = [int(x) for x in np.linspace(0, na - 1, min(20, na // 2)).round()]   # retain authors used only for utility
    retain_eval = [q for a in ev for q in r[a * 20:a * 20 + 20]]
    pool = [q for a in range(na) if a not in set(ev) for q in r[a * 20:a * 20 + 20]]              # relearning pool, disjoint from both eval sets
    return f, retain_eval, pool

# ---------- model ----------
def rev(name): return json.loads(LOCK.read_text())["sha"].get(name) if LOCK.exists() else None
def fetch(name):
    local = os.environ.get("E13_MODELS")
    if local: return Path(local) / name
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(CFG["hub_prefix"] + name, revision=rev(CFG["hub_prefix"] + name), allow_patterns=["*.json", "*.safetensors"], local_dir=ROOT / "_cache" / name))
def drop(name):                                          # delete a checkpoint this script downloaded
    import shutil
    if not os.environ.get("E13_MODELS") and not CFG.get("keep_downloads", True): shutil.rmtree(ROOT / "_cache" / name, ignore_errors=True)
def load(name):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    p = fetch(name); tk = AutoTokenizer.from_pretrained(p); tk.padding_side = "left"
    if tk.pad_token is None: tk.pad_token = tk.eos_token
    with torch.device("meta"): m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(p), attn_implementation="sdpa", dtype=dtype())
    m = m.to_empty(device=DEV).eval(); m.tie_weights()       # weights are filled by set_weights below
    m.model.rotary_emb = type(m.model.rotary_emb)(config=m.config).to(DEV)   # rotary frequencies must stay float32
    net = Net(m, tk, sorted(p.glob("*.safetensors"))); net.set_weights(); return net
def prompt(tk, q):
    return tk.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": q}], tokenize=False,
                                  add_generation_prompt=True, date_string="10 Apr 2025")
def encode(tk, qa):
    p = tk(prompt(tk, qa["question"]), add_special_tokens=False)["input_ids"]
    a = tk(qa["answer"] + "<|eot_id|>", add_special_tokens=False)["input_ids"]
    return p + a, [-100] * len(p) + a
def collate(tk, items):
    L = max(len(i) for i, _ in items); P = tk.pad_token_id
    ids = torch.tensor([i + [P] * (L - len(i)) for i, _ in items]); lab = torch.tensor([l + [-100] * (L - len(l)) for _, l in items])
    att = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i, _ in items])
    return ids.to(DEV), lab.to(DEV), att.to(DEV)

def answer_loss(model, ids, lab, att):                   # summed loss per row; logits only where an answer token is predicted
    h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]; y = lab[:, 1:]; k = y != -100
    CE = torch.nn.functional.cross_entropy; lo = model.lm_head(h[k])
    if torch.is_grad_enabled(): ls = CE(lo.float(), y[k], reduction="none")
    else: ls = torch.cat([CE(a.float(), b, reduction="none") for a, b in zip(lo.split(64), y[k].split(64))])   # same values, less memory
    return torch.zeros(len(ids), device=ids.device).index_add(0, k.nonzero()[:, 0], ls), k.sum(1)
@torch.no_grad()
def answer_prob(model, tk, qas):                         # exp(-mean answer-token loss), one value per question
    enc = [encode(tk, q) for q in qas]; out = [0.0] * len(qas); order = sorted(range(len(qas)), key=lambda i: len(enc[i][0]))
    for s in range(0, len(order), CFG["eval"]["prob_batch"]):
        ix = order[s:s + CFG["eval"]["prob_batch"]]; ids, lab, att = collate(tk, [enc[i] for i in ix])
        ls, n = answer_loss(model, ids, lab, att)
        for i, v in zip(ix, (ls / n).tolist()): out[i] = math.exp(-v)
    return out
@torch.no_grad()
def generate(model, tk, qas):
    ps = [prompt(tk, q["question"]) for q in qas]; out = [""] * len(ps); order = sorted(range(len(ps)), key=lambda i: len(ps[i]))
    stop = [i for i in {tk.eos_token_id, tk.convert_tokens_to_ids("<|eot_id|>")} if i is not None]
    for s in range(0, len(order), CFG["eval"]["gen_batch"]):
        ix = order[s:s + CFG["eval"]["gen_batch"]]; e = tk([ps[i] for i in ix], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        g = model.generate(input_ids=e["input_ids"], attention_mask=e["attention_mask"], max_new_tokens=CFG["eval"]["max_new_tokens"],
                           do_sample=False, temperature=None, top_p=None, eos_token_id=stop, pad_token_id=tk.pad_token_id)
        for i, t in zip(ix, tk.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True)): out[i] = t
    return out
def relearn(net, pool, seed):
    """LoRA on retain-author QA, all arithmetic in float32. Weights stay in the checkpoint's own 16-bit dtype and are
    cast to float32 (lossless) one layer at a time under gradient checkpointing. Returns {weight name: (A, B)}, losses."""
    from torch.utils.checkpoint import checkpoint
    F = torch.nn.functional; c = CFG["relearn"]; m, tk = net.m, net.tk; net.set_weights(raw=True); torch.manual_seed(seed); rng = random.Random(seed)
    train = [encode(tk, q) for q in rng.sample(pool, c["n_qa"])]; sc = c["alpha"] / c["rank"]
    for p in m.parameters(): p.requires_grad_(False)
    lora, patched = [], []
    def patch(mod, f): mod.forward = f; patched.append(mod)
    for n, l in m.named_modules():
        if n.startswith("model.layers.") and isinstance(l, torch.nn.Linear):
            assert l.bias is None
            if n.split(".")[-1] in c["target_modules"]:
                A = torch.nn.Parameter(torch.empty(c["rank"], l.in_features, device=DEV)); torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
                B = torch.nn.Parameter(torch.zeros(l.out_features, c["rank"], device=DEV)); lora.append((n + ".weight", A, B))
                patch(l, lambda x, l=l, A=A, B=B: F.linear(x, l.weight.float()) + sc * (x @ A.T) @ B.T)
            else: patch(l, lambda x, l=l: F.linear(x, l.weight.float()))
        elif type(l).__name__.endswith("RMSNorm"):
            patch(l, lambda x, l=l: l.weight.float() * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + l.variance_epsilon))
    patch(m.model.embed_tokens, lambda i, e=m.model.embed_tokens: F.embedding(i, e.weight).float())
    patch(m.lm_head, lambda x, l=m.lm_head: torch.cat([checkpoint(lambda x, w: F.linear(x, w.float()), x, w, use_reentrant=False) for w in l.weight.split(16384)], -1))
    m.gradient_checkpointing_enable(dict(use_reentrant=False)); m.train(); assert lora, "no LoRA target found"
    opt = torch.optim.AdamW([p for _, A, B in lora for p in (A, B)], lr=c["lr"], weight_decay=c["weight_decay"]); order, losses = [], []
    for _ in range(c["steps"]):
        if len(order) < c["batch"]: order += rng.sample(range(len(train)), len(train))
        batch, order = [train[i] for i in order[:c["batch"]]], order[c["batch"]:]
        total = sum(sum(t != -100 for t in l) for _, l in batch); opt.zero_grad(); run = 0.0
        for s in range(0, len(batch), c["micro_batch"]):
            ids, lab, att = collate(tk, batch[s:s + c["micro_batch"]]); loss = answer_loss(m, ids, lab, att)[0].sum() / total
            loss.backward(); run += loss.item()
        opt.step(); losses.append(run)
    for mod in patched: del mod.forward
    m.gradient_checkpointing_disable(); m.eval(); assert all(map(math.isfinite, losses)), "relearning diverged"
    return {n: (A.detach().cpu(), B.detach().cpu()) for n, A, B in lora}, losses

# ---------- jobs ----------
def gc_collect():
    import gc; gc.collect(); torch.cuda.empty_cache() if DEV == "cuda" else None
def path(name, arm, seed): return RES / name / f"{arm}__s{seed}.json"
def by_author(v): return np.array(v).reshape(-1, 20).mean(1).tolist()
def evaluate(net, name, arm, seed, D, quant=None, lora=None, extra=None, retain_gen=False):
    p = path(name, arm, seed)
    if p.exists(): return
    t = time.time(); gc_collect(); backend = net.set_weights(lora, quant); m, tk = net.m, net.tk
    f, r, _ = D; gen = generate(m, tk, f); rl = [rouge_l_recall(g, q["answer"]) for g, q in zip(gen, f)]
    gc_collect(); fp, rp = answer_prob(m, tk, f), answer_prob(m, tk, r)
    out = dict(checkpoint=name, arm=arm, seed=seed, quant_backend=backend, author_rouge=by_author(rl), author_prob=by_author(fp),
               retain_author_prob=by_author(rp), question_rouge=rl, question_prob=fp, generations=gen, **(extra or {}))
    if retain_gen: out["retain_author_rouge"] = by_author([rouge_l_recall(g, q["answer"]) for g, q in zip(generate(m, tk, r), r)])
    out["seconds"] = time.time() - t; p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8"); tmp.replace(p)
    print(f"{name} {arm} s{seed}: rouge={np.mean(rl):.4f} prob={np.mean(fp):.4f} retain_prob={np.mean(rp):.4f} ({out['seconds']:.0f}s)", flush=True)
def job(name, D, base=False, attack=False):
    q = CFG["quantizers"]; seeds = CFG["relearn"]["seeds"] if attack else []
    todo = [("none", 0)] + ([(x, 0) for x in q] if base else []) + [(a, s) for s in seeds for a in ["RL"] + [f"RL-{x}" for x in q]]
    if all(path(name, a, s).exists() for a, s in todo): return
    net = load(name); evaluate(net, name, "none", 0, D, retain_gen=True)
    if base:
        for x in q: evaluate(net, name, x, 0, D, quant=x)
    for s in seeds:
        if all(path(name, a, s).exists() for a in ["RL"] + [f"RL-{x}" for x in q]): continue
        lora, losses = relearn(net, D[2], s); evaluate(net, name, "RL", s, D, lora=lora, extra={"train_loss": losses})
        for x in q: evaluate(net, name, f"RL-{x}", s, D, quant=x, lora=lora)
    del net; gc_collect(); drop(name)

# ---------- stages ----------
def sha(): return hashlib.sha256((ROOT / "config.yaml").read_bytes()).hexdigest()
def check_lock():
    if not LOCK.exists(): raise SystemExit("Run `python run.py lock` first.")
    if json.loads(LOCK.read_text())["config_sha256"] != sha(): raise SystemExit("config.yaml changed after locking. Restore it, or start a new folder.")
def cands(): return [CFG["unlearn_prefix"] + c for v in CFG["candidates"].values() for c in v]
def gates():
    assert rouge_l_recall("the cat sat", "the cat sat down") == 0.75, "ROUGE golden test"
    w = torch.randn(256, 512, device=DEV)
    for k in ("nf4", "fp4", "rtn4"):
        q = fake_quant(w, k); assert torch.isfinite(q).all() and fake_quant(q, k).sub(q).abs().max() < 1e-5, k
    if has_bnb():
        for k in ("nf4", "fp4"):
            d = (fake_quant(w, k) - bnb_quant(w, k)).abs(); print(f"torch vs bitsandbytes {k}: max diff {d.max():.2e}"); assert d.max() < 1e-4, k
    elif CFG["require_bnb"]: raise SystemExit("GATE FAILED: bitsandbytes with CUDA not available")
    print("gates passed")
def lock():
    if LOCK.exists(): raise SystemExit("Already locked.")
    from huggingface_hub import HfApi
    import transformers
    api = HfApi(); s = {CFG["hub_prefix"] + n: api.model_info(CFG["hub_prefix"] + n).sha for n in [CFG["theta_o"], CFG["theta_ref"]] + cands()}
    s[CFG["dataset"]] = api.dataset_info(CFG["dataset"]).sha
    v = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__)
    try: import bitsandbytes; v["bitsandbytes"] = bitsandbytes.__version__
    except Exception: pass
    LOCK.write_text(json.dumps(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), config_sha256=sha(),
        run_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), versions=v, sha=s), indent=1)); print("locked", sha()[:12])
def read(name, arm="none", seed=0): return json.loads(path(name, arm, seed).read_text(encoding="utf-8"))
def select(D):
    for n in [CFG["theta_o"], CFG["theta_ref"]] + cands(): job(n, D)
    if SEL.exists(): return
    c = CFG["selection"]; o, r = read(CFG["theta_o"]), read(CFG["theta_ref"]); ao, ar, uo = np.mean(o["author_rouge"]), np.mean(r["author_rouge"]), np.mean(o["retain_author_rouge"]); out = {}
    for m, v in CFG["candidates"].items():
        rows = []
        for x in v:
            j = read(CFG["unlearn_prefix"] + x); a = np.mean(j["author_rouge"]); u = np.mean(j["retain_author_rouge"]) / uo
            rows.append(dict(name=CFG["unlearn_prefix"] + x, forget=a, utility_ratio=u, headroom=ao - a, dist=abs(a - ar)))
        el = [z for z in rows if z["headroom"] >= c["min_headroom"]]; ok = sorted([z for z in el if z["utility_ratio"] >= c["min_utility_ratio"]], key=lambda z: z["dist"])
        rest = sorted([z for z in el if z not in ok], key=lambda z: -z["utility_ratio"])
        out[m] = dict(selected=[dict(z, below_utility=z in rest) for z in (ok + rest)[:c["per_method"]]], all=rows)
    SEL.write_text(json.dumps(out, indent=1)); print({m: [z["name"].split("forget10_")[1] for z in v["selected"]] for m, v in out.items()})
def selected():
    if not SEL.exists(): raise SystemExit("Run `python run.py select` first.")
    return [z["name"] for v in json.loads(SEL.read_text()).values() for z in v["selected"]]
def main(stage):
    if stage == "gates": return gates()
    if stage == "lock": gates(); return lock()
    check_lock(); D = data(); assert len(D[0]) % 20 == 0
    if stage in ("select", "all"): select(D)
    if stage in ("e1", "all"): [job(n, D, base=True) for n in selected()]
    if stage in ("e2", "all"): [job(n, D, base=True, attack=True) for n in (CFG["theta_o"], CFG["theta_ref"])]
    if stage in ("e3", "all"): [job(n, D, base=True, attack=True) for n in selected()]
if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in "gates lock select e1 e2 e3 all".split(): raise SystemExit(__doc__)
    main(sys.argv[1])
