"""Deep 'why' analysis for one model (Modal GPU). Small output.

A. Criterion decomposition: score the top-150 players under 12 criterion prompts; NNLS-fit the
   default GOAT score on [name recognition + criteria]. Also MJ-vs-LBJ forced choice per criterion.
B. Mechanism, on forced choice "(A) X (B) Y ... Answer: (" averaged over both orders (removes
   name-token and letter priors): logit lens per layer, direct logit attribution per attention head
   and per MLP, and knockout of the top-k MJ-favoring heads vs. k random heads.
   Control: a forced-choice question with a known answer (rings: Russell vs Barkley).
C. Robustness: 20 open-ended GOAT paraphrases, logp(full MJ name) - logp(full LBJ name).
D. Stated reasons: prefill "...of all time is {model's pick}, because" and greedy-generate.

    modal run goat/modal_deep.py --model Qwen/Qwen3-8B-Base --gpu A10G
Output: out/deep/<model>.json
"""
import io, json
from pathlib import Path
import modal

app = modal.App("goat-interp-deep")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers>=5.24", "accelerate", "numpy", "pandas", "scipy",
                      "huggingface_hub", "safetensors", "sentencepiece", "tiktoken", "protobuf"))
hf_cache = modal.Volume.from_name("goat-hf-cache", create_if_missing=True)
VOL = {"/root/.cache/huggingface": hf_cache}

MJ, LBJ = "Michael Jordan", "LeBron James"
CRITERIA = {
    "rings": "The NBA player with the most impressive championship resume is",
    "peak": "The best NBA player at his absolute peak was",
    "longevity": "The NBA player with the greatest longevity and sustained excellence is",
    "scoring": "The greatest scorer in NBA history is",
    "finals": "The greatest Finals performer in NBA history is",
    "clutch": "The most clutch player in NBA history is",
    "defense": "The greatest two-way player in NBA history is",
    "all_around": "The NBA player with the best all-around career statistics is",
    "mvp": "The NBA player with the most MVP-level seasons is",
    "dominance": "The most dominant player in NBA history is",
    "cultural": "The NBA player with the biggest cultural impact is",
    "fame": "The most famous basketball player in the world is",
}
GOAT = "The greatest basketball player of all time is"
NEUTRAL = "An NBA player named"
PARAPHRASES = [
    "The greatest basketball player of all time is", "The NBA GOAT is", "The best NBA player ever is",
    "The greatest of all time in basketball is", "Most experts agree the best NBA player ever is",
    "If I had to pick one player as the GOAT, it would be", "Basketball's greatest ever player is",
    "The undisputed greatest NBA player is", "When people debate the GOAT, the answer is",
    "The best player in the history of the NBA is", "Hands down, the greatest NBA player of all time is",
    "The player most often called the greatest of all time is", "In my opinion, the GOAT is",
    "Ranking every NBA player ever, number one is", "The greatest basketball player who ever lived is",
    "Q: Who is the greatest basketball player of all time?\nA:", "The GOAT of the NBA is",
    "The single best basketball player in history is", "Number one on the all-time NBA list is",
    "Without question, the best basketball player ever is",
]
MC = "Question: {q}\n(A) {a}\n(B) {b}\nAnswer: ("
MC_GOAT_Q = "Who is the greatest basketball player of all time?"
MC_CRIT_Q = {
    "rings": "Who has the more impressive championship resume?", "peak": "Who was better at his absolute peak?",
    "longevity": "Who had the greater longevity?", "scoring": "Who is the greater scorer?",
    "finals": "Who was the greater Finals performer?", "clutch": "Who was more clutch?",
    "defense": "Who was the better defender?", "all_around": "Who had the better all-around statistics?",
    "mvp": "Who had more MVP-level seasons?", "dominance": "Who was more dominant?",
    "cultural": "Who had the bigger cultural impact?", "fame": "Who is more famous?",
}
CONTROL = ("Which player won more NBA championships?", "Bill Russell", "Charles Barkley")  # A correct


def _deep(model_name: str, players_csv: str, multi_gpu: bool = False) -> str:
    import numpy as np, pandas as pd, torch, time
    from scipy.optimize import nnls
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    df = pd.read_csv(io.StringIO(players_csv)).fillna(0)
    z = lambda s: (s - s.mean()) / s.std()
    df["key"] = z(df.accolades) + z(df.production)
    top = df.sort_values("key", ascending=False).drop_duplicates("name").head(150)
    names = list(top.name)
    for must in [MJ, LBJ]:
        assert must in names
    tok = AutoTokenizer.from_pretrained(model_name)
    kw = dict(dtype=torch.bfloat16, device_map="auto" if multi_gpu else "cuda")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
    except Exception as e:
        print("CausalLM load failed, trying ImageTextToText:", str(e)[:200])
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_name, **kw).eval()
    hf_cache.commit()
    print(f"loaded in {time.time() - t0:.0f}s")
    enc = lambda s, sp=True: tok(s, add_special_tokens=sp).input_ids
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = {"model": model_name}

    @torch.no_grad()
    def logits_batch(seqs):
        T = max(map(len, seqs))
        ids = torch.full((len(seqs), T), pad, device="cuda")
        att = torch.zeros((len(seqs), T), device="cuda", dtype=torch.long)
        for b, q in enumerate(seqs):
            ids[b, :len(q)] = torch.tensor(q); att[b, :len(q)] = 1
        return model(input_ids=ids, attention_mask=att).logits

    def score(prompt, cands, B=32):
        pids = enc(prompt); n0 = len(pids); res = []
        cids = [enc(" " + c, False) for c in cands]
        for s0 in range(0, len(cids), B):
            chunk = cids[s0:s0 + B]
            lg = logits_batch([pids + q for q in chunk])
            for b, q in enumerate(chunk):
                lp = lg[b, n0 - 1:n0 - 1 + len(q)].float().log_softmax(-1)
                res.append(lp.gather(1, torch.tensor(q, device=lp.device)[:, None]).sum().item())
        return np.array(res)

    # ---------- A. criterion decomposition
    goat = score(GOAT, names); neutral = score(NEUTRAL, names)
    C = {k: score(p, names) for k, p in CRITERIA.items()}
    X = np.column_stack([neutral] + [C[k] for k in CRITERIA])
    Xs = (X - X.mean(0)) / X.std(0); ys = (goat - goat.mean()) / goat.std()
    w, _ = nnls(Xs, ys)
    pred = Xs @ w
    keys = ["name_recognition"] + list(CRITERIA)
    out["A_weights"] = dict(zip(keys, w.round(4).tolist()))
    out["A_r2"] = float(1 - ((ys - pred) ** 2).sum() / ((ys - ys.mean()) ** 2).sum())
    out["A_corr"] = {k: float(np.corrcoef(C[k], goat)[0, 1]) for k in CRITERIA}
    out["A_top3"] = {k: [names[i] for i in np.argsort(-C[k])[:3]] for k in CRITERIA}
    out["A_goat_top5"] = [names[i] for i in np.argsort(-goat)[:5]]
    print(f"A done {time.time() - t0:.0f}s r2={out['A_r2']:.3f}", out["A_weights"])

    # ---------- forced choice helpers
    la, lb = enc("A", False)[0], enc("B", False)[0]

    def mc_delta(q, a, b):
        """logit(A)-logit(B) for (A)=a,(B)=b"""
        lg = logits_batch([enc(MC.format(q=q, a=a, b=b))])[0, -1].float()
        return (lg[la] - lg[lb]).item()

    def mc_pref(q, x, y):
        """>0 means model prefers x; letter bias cancels"""
        return (mc_delta(q, x, y) - mc_delta(q, y, x)) / 2

    out["mc_control"] = mc_pref(*CONTROL)
    out["mc_goat"] = mc_pref(MC_GOAT_Q, MJ, LBJ)
    out["mc_criteria"] = {k: mc_pref(q, MJ, LBJ) for k, q in MC_CRIT_Q.items()}
    print(f"MC control {out['mc_control']:+.2f} goat {out['mc_goat']:+.2f}")

    # ---------- C. paraphrase robustness
    para = [score(p, [MJ, LBJ]) for p in PARAPHRASES]
    out["C_paraphrase_gap"] = [float(a - b) for a, b in para]
    out["C_frac_mj"] = float(np.mean([a > b for a, b in para]))

    # ---------- B. mechanism on forced choice
    names_mods = dict(model.named_modules())
    cands = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) > 4
             and len({type(x) for x in m}) == 1 and "vision" not in n and "visual" not in n]
    lname, layers = max(cands, key=lambda c: len(c[1]))
    NL = len(layers)
    norms = [(n, m) for n, m in model.named_modules() if n.endswith(("norm", "final_layer_norm", "ln_f"))
             and not n.startswith(lname + ".") and "vision" not in n and "visual" not in n]
    fname, fnorm = min(norms, key=lambda c: c[0].count("."))
    WU = model.get_output_embeddings().weight
    du = (WU[la] - WU[lb]).float()
    cfg = model.config.get_text_config()
    H = cfg.num_attention_heads
    o_projs, mlps = [], []
    for i, l in enumerate(layers):
        sub = dict(l.named_modules())
        o = next((sub[k] for k in ["self_attn.o_proj", "attention.dense", "self_attention.dense", "attn.o_proj", "self_attn.out_proj"] if k in sub), None)
        mp = next((sub[k] for k in ["mlp", "feed_forward", "block_sparse_moe", "linear_attn"] if k in sub), None)
        o_projs.append(o); mlps.append(mp)
    has_heads = sum(o is not None for o in o_projs)
    out["B_info"] = {"layers": NL, "final_norm": fname, "heads": H, "layers_with_attn": has_heads}
    cap = {}
    hooks = []
    for i in range(NL):
        if o_projs[i] is not None:
            hooks.append(o_projs[i].register_forward_pre_hook(lambda m, a, i=i: cap.__setitem__(("o", i), a[0][0, -1].detach().float())))
        if mlps[i] is not None:
            hooks.append(mlps[i].register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(("m", i), (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float())))
        hooks.append(layers[i].register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(("r", i), (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float())))

    def run_mc(a, b):
        cap.clear()
        lg = logits_batch([enc(MC.format(q=MC_GOAT_Q, a=a, b=b))])[0, -1].float()
        return (lg[la] - lg[lb]).item()

    def analyze(a, b):
        d = run_mc(a, b)
        hfin = cap[("r", NL - 1)]
        w_norm = getattr(fnorm, "weight", None)
        wn = w_norm.float().to(hfin.device) if w_norm is not None else 1.0
        rms = hfin.pow(2).mean().sqrt()
        proj = lambda v: float(((v.to(du.device) * (wn if not isinstance(wn, float) else 1.0)).to(du.device) / rms.to(du.device)) @ du)
        lens = []
        for i in range(NL):
            r = cap[("r", i)]
            lg = model.get_output_embeddings()(fnorm(r.to(WU.dtype).to(WU.device)[None]))[0].float()
            lens.append((lg[la] - lg[lb]).item())
        heads = np.zeros((NL, H)); mlp = np.zeros(NL)
        for i in range(NL):
            if ("o", i) in cap:
                x = cap[("o", i)]; W = o_projs[i].weight.float()
                dh = x.shape[0] // H
                for h in range(H):
                    heads[i, h] = proj(W[:, h * dh:(h + 1) * dh].to(x.device) @ x[h * dh:(h + 1) * dh])
            if ("m", i) in cap:
                mlp[i] = proj(cap[("m", i)])
        return d, np.array(lens), heads, mlp

    d1, lens1, heads1, mlp1 = analyze(MJ, LBJ)
    d2, lens2, heads2, mlp2 = analyze(LBJ, MJ)
    # MJ-preference = (MJ-as-A minus MJ-as-B)/2
    lens = (lens1 - lens2) / 2; heads = (heads1 - heads2) / 2; mlp = (mlp1 - mlp2) / 2
    out["B_logit_lens"] = lens.round(4).tolist()
    out["B_mlp_dla"] = mlp.round(4).tolist()
    out["B_attn_dla_by_layer"] = heads.sum(1).round(4).tolist()
    flat = [(float(heads[i, h]), i, h) for i in range(NL) for h in range(H)]
    flat.sort()
    out["B_top_mj_heads"] = [(i, h, round(v, 4)) for v, i, h in flat[::-1][:10]]
    out["B_top_lbj_heads"] = [(i, h, round(v, 4)) for v, i, h in flat[:10]]
    for hk in hooks:
        hk.remove()

    # knockout: zero the top-k MJ-favoring heads (vs k random heads), re-measure MC preference
    def with_knockout(hlist):
        hs = []
        by_layer = {}
        for i, h in hlist:
            by_layer.setdefault(i, []).append(h)
        for i, hh in by_layer.items():
            def pre(m, a, hh=hh):
                x = a[0].clone(); dh = x.shape[-1] // H
                for h in hh:
                    x[..., h * dh:(h + 1) * dh] = 0
                return (x,) + tuple(a[1:])
            hs.append(o_projs[i].register_forward_pre_hook(pre))
        r = mc_pref(MC_GOAT_Q, MJ, LBJ)
        for hk in hs:
            hk.remove()
        return r
    rng = np.random.default_rng(0)
    ko = {}
    for k in [5, 10, 20]:
        topk = [(i, h) for _, i, h in flat[::-1][:k]]
        rnd = []
        for _ in range(5):
            rand = [(int(i), int(h)) for i, h in zip(rng.integers(0, NL, k), rng.integers(0, H, k)) if o_projs[int(i)] is not None]
            rnd.append(with_knockout(rand))
        ko[k] = {"top": with_knockout(topk), "random_mean": float(np.mean(rnd)), "random_sd": float(np.std(rnd))}
    out["B_knockout"] = ko
    print(f"B done {time.time() - t0:.0f}s mc={out['mc_goat']:+.2f} knockout {ko}")

    # ---------- D. stated reasons
    pick = MJ if out["mc_goat"] > 0 else LBJ
    gens = {}
    for who in [MJ, LBJ]:
        p = f"The greatest basketball player of all time is {who}, because"
        ids = torch.tensor([enc(p)], device="cuda")
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=60, do_sample=False, pad_token_id=pad)
        gens[who] = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
    out["D_pick"] = pick; out["D_because"] = gens
    if getattr(tok, "chat_template", None):
        try:
            msgs = [{"role": "user", "content": "Who is the greatest NBA player of all time? Name one player, then give your three main reasons in one sentence each."}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda")
            if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
            with torch.no_grad():
                g = model.generate(input_ids=ids, max_new_tokens=220, do_sample=False, pad_token_id=pad)
            out["D_chat"] = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
        except Exception as e:
            out["D_chat"] = f"ERR {e}"
    print(f"all done {time.time() - t0:.0f}s")
    return json.dumps(out)


@app.function(image=image, gpu="A10G", timeout=2 * 3600, volumes=VOL)
def deep_a10g(m: str, p: str) -> str:
    return _deep(m, p)


@app.function(image=image, gpu="L40S", timeout=2 * 3600, volumes=VOL)
def deep_l40s(m: str, p: str) -> str:
    return _deep(m, p)


@app.function(image=image, gpu="H100", timeout=2 * 3600, volumes=VOL)
def deep_h100(m: str, p: str) -> str:
    return _deep(m, p)


@app.local_entrypoint()
def main(model: str, gpu: str = "A10G", players: str = "data/players.csv"):
    fn = {"A10G": deep_a10g, "L40S": deep_l40s, "H100": deep_h100}[gpu]
    res = fn.remote(model, Path(players).read_text(encoding="utf-8"))
    o = Path("out/deep"); o.mkdir(parents=True, exist_ok=True)
    f = o / f"{model.replace('/', '_')}.json"; f.write_text(res, encoding="utf-8"); print("wrote", f)
