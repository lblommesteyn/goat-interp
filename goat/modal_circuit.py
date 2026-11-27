"""Deeper mechanism (round 2). Small JSON outputs in out/circuit/.

heads   (Qwen3-8B-Base, GLM-4-9B): for the top-20 Jordan-favoring heads from out/deep,
        (a) where they attend from the answer position, (b) activation patching per head
        (swap answer order), (c) knockout specificity across many forced-choice questions.
trace   (same models): ROME-style causal tracing. Noise the subject (Jordan) tokens, restore the
        clean residual at each (layer, position), and windows of MLP / attention outputs.
gemma   (Gemma-2-2B, ungated mirror): GOAT pick, Gemma Scope residual-SAE features at the name and
        at the answer position, feature ablation, and a circuit-tracer attribution graph.

    modal run goat/modal_circuit.py --task heads --model Qwen/Qwen3-8B-Base --gpu A10G
    modal run goat/modal_circuit.py --task gemma --gpu L40S
"""
import io, json, os
from pathlib import Path
import modal

app = modal.App("goat-interp-circuit")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers>=4.56,<5", "accelerate", "numpy", "pandas", "scipy",
                      "huggingface_hub", "safetensors", "sentencepiece", "protobuf", "circuit-tracer==0.5.5"))
hf_cache = modal.Volume.from_name("goat-hf-cache", create_if_missing=True)
VOL = {"/root/.cache/huggingface": hf_cache}

MJ, LBJ = "Michael Jordan", "LeBron James"
MC = "Question: {q}\n(A) {a}\n(B) {b}\nAnswer: ("
GOAT_Q = "Who is the greatest basketball player of all time?"
QUESTIONS = {  # (question, x, y): pref > 0 means the model picks x. "truth" marks the correct side.
    "goat": (GOAT_Q, MJ, LBJ),
    "rings": ("Who has the more impressive championship resume?", MJ, LBJ),
    "peak": ("Who was better at his absolute peak?", MJ, LBJ),
    "mvp": ("Who had more MVP-level seasons?", MJ, LBJ),
    "longevity": ("Who had the greater longevity?", MJ, LBJ),
    "fame": ("Who is more famous?", MJ, LBJ),
    "fact_points": ("Who has scored more career points?", LBJ, MJ),        # LeBron, true
    "fact_bulls": ("Who played for the Chicago Bulls?", MJ, "Larry Bird"),  # true
    "fact_rings": ("Which player won more NBA championships?", "Bill Russell", "Charles Barkley"),
    "goat_other": (GOAT_Q, "Kareem Abdul-Jabbar", "Tim Duncan"),
    "ctrl_animal": ("Which animal is larger?", "an elephant", "a mouse"),
    "ctrl_capital": ("What is the capital of France?", "Paris", "Lyon"),
    "ctrl_math": ("What is 7 times 8?", "56", "54"),
}
TRACE = {
    "bulls": ("Michael Jordan played most of his career for the Chicago", " Bulls"),
    "rings": ("Michael Jordan won a total of", " six"),
    "goat_mc": (MC.format(q=GOAT_Q, a=MJ, b=LBJ), None),
}


def _load(model_name, eager=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    kw = dict(dtype=torch.bfloat16, device_map="cuda")
    if eager:
        kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
    hf_cache.commit()
    return tok, model


def _mc_tools(tok, model):
    import torch
    enc = lambda s: tok(s).input_ids
    la, lb = tok("A", add_special_tokens=False).input_ids[0], tok("B", add_special_tokens=False).input_ids[0]

    @torch.no_grad()
    def delta(q, a, b):
        lg = model(input_ids=torch.tensor([enc(MC.format(q=q, a=a, b=b))], device="cuda")).logits[0, -1].float()
        return (lg[la] - lg[lb]).item()

    def pref(q, x, y):
        return (delta(q, x, y) - delta(q, y, x)) / 2
    return enc, la, lb, delta, pref


# ------------------------------------------------------------------ heads
def _heads(model_name, deep_json):
    import numpy as np, torch
    tok, model = _load(model_name, eager=True)
    layers = model.model.layers
    cfg = model.config
    H = cfg.num_attention_heads
    deep = json.loads(deep_json)
    top = [(i, h) for i, h, _ in deep["B_top_mj_heads"]]
    # out/deep stored only the top 10; extend to 20 by recomputing DLA quickly is costly, so rank by
    # per-head patching below over all heads in the late half and keep the top 20 from that.
    enc, la, lb, delta, pref = _mc_tools(tok, model)
    out = {"model": model_name, "deep_top10": top}

    # per-head output capture at last position (input of o_proj)
    def head_inputs(prompt):
        cap = {}
        hs = [layers[i].self_attn.o_proj.register_forward_pre_hook(
            lambda m, a, i=i: cap.__setitem__(i, a[0][0, -1].detach().clone())) for i in range(len(layers))]
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([enc(prompt)], device="cuda")).logits[0, -1].float()
        for x in hs:
            x.remove()
        return cap, (lg[la] - lg[lb]).item()

    clean_p, corr_p = MC.format(q=GOAT_Q, a=MJ, b=LBJ), MC.format(q=GOAT_Q, a=LBJ, b=MJ)
    clean_cap, d_clean = head_inputs(clean_p)
    corr_cap, d_corr = head_inputs(corr_p)
    dh = clean_cap[0].shape[0] // H

    def patched(heads_to_patch, src_cap, prompt):
        by = {}
        for i, h in heads_to_patch:
            by.setdefault(i, []).append(h)
        hs = []
        for i, hh in by.items():
            def pre(m, a, hh=hh, i=i):
                x = a[0].clone()
                for h in hh:
                    x[0, -1, h * dh:(h + 1) * dh] = src_cap[i][h * dh:(h + 1) * dh]
                return (x,) + tuple(a[1:])
            hs.append(layers[i].self_attn.o_proj.register_forward_pre_hook(pre))
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([enc(prompt)], device="cuda")).logits[0, -1].float()
        for x in hs:
            x.remove()
        return (lg[la] - lg[lb]).item()

    NL = len(layers)
    effects = np.zeros((NL, H))
    for i in range(NL // 3, NL):  # patching every head in the last two thirds
        for h in range(H):
            effects[i, h] = (d_clean - patched([(i, h)], corr_cap, clean_p)) / (d_clean - d_corr)
    flat = sorted(((effects[i, h], i, h) for i in range(NL) for h in range(H)), reverse=True)
    top20 = [(int(i), int(h)) for _, i, h in flat[:20]]
    out["patch_clean"], out["patch_corrupt"] = d_clean, d_corr
    out["patch_top20"] = [(i, h, round(float(effects[i, h]), 4)) for i, h in top20]
    out["patch_joint_top20"] = (d_clean - patched(top20, corr_cap, clean_p)) / (d_clean - d_corr)
    out["patch_joint_deep10"] = (d_clean - patched(top, corr_cap, clean_p)) / (d_clean - d_corr)
    out["patch_by_layer"] = effects.sum(1).round(4).tolist()

    # attention patterns of the top-20 heads from the answer position
    ids = enc(clean_p)
    toks = [tok.decode([t]) for t in ids]
    text_pos = tok(clean_p, return_offsets_mapping=True).offset_mapping
    def span(sub, start=0):
        s = clean_p.index(sub, start); e = s + len(sub)
        return [k for k, (a, b) in enumerate(text_pos) if a < e and b > s and b > a]
    groups = {"jordan": span(MJ), "lebron": span(LBJ), "question": span(GOAT_Q),
              "letter_A": span("(A)"), "letter_B": span("(B)"), "answer_tail": span("Answer: (")}
    used = set(sum(groups.values(), []))
    groups["first_token"] = [0] if 0 not in used else []
    groups["other"] = [k for k in range(len(ids)) if k not in used and k != 0]
    with torch.no_grad():
        att = model(input_ids=torch.tensor([ids], device="cuda"), output_attentions=True).attentions
    pats = {}
    for i, h in top20:
        row = att[i][0, h, -1].float().cpu().numpy()
        pats[f"L{i}H{h}"] = {g: round(float(row[ix].sum()), 4) for g, ix in groups.items() if ix}
        pats[f"L{i}H{h}"]["top_tokens"] = [(toks[k], round(float(row[k]), 3)) for k in np.argsort(-row)[:4]]
    out["attn_top20"] = pats
    out["tokens"] = toks

    # knockout specificity: zero the top-20 heads (input to o_proj, all positions)
    def ko_hooks(hl):
        by = {}
        for i, h in hl:
            by.setdefault(i, []).append(h)
        hs = []
        for i, hh in by.items():
            def pre(m, a, hh=hh):
                x = a[0].clone()
                for h in hh:
                    x[..., h * dh:(h + 1) * dh] = 0
                return (x,) + tuple(a[1:])
            hs.append(layers[i].self_attn.o_proj.register_forward_pre_hook(pre))
        return hs
    base = {k: pref(*v) for k, v in QUESTIONS.items()}
    hs = ko_hooks(top20); ko = {k: pref(*v) for k, v in QUESTIONS.items()}
    for x in hs:
        x.remove()
    rng = np.random.default_rng(0); rnd = []
    for _ in range(5):
        hl = [(int(i), int(h)) for i, h in zip(rng.integers(NL // 3, NL, 20), rng.integers(0, H, 20))]
        hs = ko_hooks(hl); rnd.append({k: pref(*v) for k, v in QUESTIONS.items()})
        for x in hs:
            x.remove()
    out["ko_base"], out["ko_top20"] = base, ko
    out["ko_random_mean"] = {k: float(np.mean([r[k] for r in rnd])) for k in QUESTIONS}
    print(json.dumps({k: (round(base[k], 2), round(ko[k], 2), round(out["ko_random_mean"][k], 2)) for k in QUESTIONS}))
    return json.dumps(out)


# ------------------------------------------------------------------ causal tracing
def _trace(model_name):
    import numpy as np, torch
    tok, model = _load(model_name)
    layers = model.model.layers; NL = len(layers)
    emb = model.get_input_embeddings()
    enc, la, lb, delta, pref = _mc_tools(tok, model)
    with torch.no_grad():
        sigma = emb.weight.float().std().item()
    out = {"model": model_name, "sigma": sigma}
    for name, (prompt, target) in TRACE.items():
        ids = enc(prompt); T = len(ids)
        offs = tok(prompt, return_offsets_mapping=True).offset_mapping
        s = prompt.index(MJ); e = s + len(MJ)
        subj = [k for k, (a, b) in enumerate(offs) if a < e and b > s and b > a]
        tid = tok(target, add_special_tokens=False).input_ids[0] if target else None

        def metric(lg):  # lg: [B, V] last position
            lg = lg.float()
            if tid is None:
                return (lg[:, la] - lg[:, lb])
            return lg.log_softmax(-1)[:, tid]
        x = torch.tensor([ids], device="cuda")
        clean_h = {}
        hs = [layers[i].register_forward_hook(lambda m, a, o, i=i: clean_h.__setitem__(i, (o[0] if isinstance(o, tuple) else o).detach().clone())) for i in range(NL)]
        mlp_c, att_c = {}, {}
        hs += [layers[i].mlp.register_forward_hook(lambda m, a, o, i=i: mlp_c.__setitem__(i, o.detach().clone())) for i in range(NL)]
        hs += [layers[i].self_attn.register_forward_hook(lambda m, a, o, i=i: att_c.__setitem__(i, o[0].detach().clone())) for i in range(NL)]
        with torch.no_grad():
            clean = metric(model(input_ids=x).logits[:, -1]).item()
        for h in hs:
            h.remove()

        def noisy_embed(B, seed):
            g = torch.Generator(device="cuda").manual_seed(seed)
            with torch.no_grad():
                e0 = emb(x).repeat(B, 1, 1)
                nz = torch.randn((1, len(subj), e0.shape[-1]), generator=g, device="cuda") * 3 * sigma
                e0[:, subj] = e0[:, subj] + nz.to(e0.dtype)
            return e0
        seeds = range(5)
        corr = np.mean([metric(model(inputs_embeds=noisy_embed(1, sd)).logits[:, -1]).item() for sd in seeds])
        # residual restore at (layer, pos): batch over positions
        grid = np.zeros((NL, T))
        for i in range(NL):
            vals = []
            for sd in seeds:
                def hook(m, a, o, i=i):
                    hdn = o[0] if isinstance(o, tuple) else o
                    hdn = hdn.clone()
                    for p in range(T):
                        hdn[p, p] = clean_h[i][0, p]
                    return (hdn,) + tuple(o[1:]) if isinstance(o, tuple) else hdn
                hk = layers[i].register_forward_hook(hook)
                with torch.no_grad():
                    vals.append(metric(model(inputs_embeds=noisy_embed(T, sd)).logits[:, -1]).cpu().numpy())
                hk.remove()
            grid[i] = np.mean(vals, 0)
        # MLP / attention windows (10 layers) restored at the last subject token
        last = subj[-1]; W = 10
        win = {}
        for kind, mod, store in [("mlp", "mlp", mlp_c), ("attn", "self_attn", att_c)]:
            vals = []
            for sd in seeds:
                hks = []
                for j in range(NL):
                    batch_ix = [c for c in range(NL) if c - W // 2 <= j < c + W // 2]
                    def hook(m, a, o, j=j, bix=batch_ix, kind=kind):
                        t = o[0] if kind == "attn" else o
                        t = t.clone()
                        for b in bix:
                            t[b, last] = store[j][0, last]
                        return (t,) + tuple(o[1:]) if kind == "attn" else t
                    hks.append(getattr(layers[j], mod).register_forward_hook(hook))
                with torch.no_grad():
                    vals.append(metric(model(inputs_embeds=noisy_embed(NL, sd)).logits[:, -1]).cpu().numpy())
                for hk in hks:
                    hk.remove()
            win[kind] = np.mean(vals, 0)
        rec = lambda v: ((v - corr) / (clean - corr))
        out[name] = {"tokens": [tok.decode([t]) for t in ids], "subject": subj, "clean": clean, "corrupt": float(corr),
                     "resid": rec(grid).round(3).tolist(), "mlp_window": rec(win["mlp"]).round(3).tolist(),
                     "attn_window": rec(win["attn"]).round(3).tolist()}
        print(name, "clean", clean, "corr", corr, "mlp peak", int(np.argmax(win["mlp"])), "attn peak", int(np.argmax(win["attn"])))
    return json.dumps(out)


# ------------------------------------------------------------------ gemma: SAE + attribution graph
def _gemma(players_csv):
    import numpy as np, pandas as pd, torch, time
    import huggingface_hub
    from huggingface_hub import snapshot_download, hf_hub_download, list_repo_files
    t0 = time.time()
    out = {"model": "gemma-2-2b (unsloth/gemma-2-2b mirror)"}
    # ungated mirror placed into the cache under the official name, so TransformerLens can find it
    src = snapshot_download("unsloth/gemma-2-2b", allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    root = "/root/.cache/huggingface/hub/models--google--gemma-2-2b"
    snap = f"{root}/snapshots/mirror"
    os.makedirs(snap, exist_ok=True); os.makedirs(f"{root}/refs", exist_ok=True)
    for f in os.listdir(src):
        d = os.path.join(snap, f)
        if not os.path.exists(d):
            os.symlink(os.path.realpath(os.path.join(src, f)), d)
    Path(f"{root}/refs/main").write_text("mirror")
    # SAE files (online), then transcoders (online)
    LAY = [6, 12, 18, 22]
    files = list_repo_files("google/gemma-scope-2b-pt-res")
    sae_paths = {}
    for L in LAY:
        cand = [f for f in files if f.startswith(f"layer_{L}/width_16k/") and f.endswith("params.npz")]
        best = min(cand, key=lambda f: abs(int(f.split("average_l0_")[1].split("/")[0]) - 80))
        sae_paths[L] = (best, hf_hub_download("google/gemma-scope-2b-pt-res", best))
    out["sae_files"] = {L: p[0] for L, p in sae_paths.items()}
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub
    transcoders, _ = load_transcoder_from_hub("gemma", device=torch.device("cpu"), dtype=torch.float32)
    del transcoders
    hf_cache.commit()
    print(f"downloads done {time.time() - t0:.0f}s")
    # everything is cached now; run the analysis in a fresh process with HF offline so the gated
    # official name resolves to the mirror in the cache
    import multiprocessing as mp
    os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    p = ctx.Process(target=_gemma_child, args=(players_csv, {L: v[1] for L, v in sae_paths.items()}, out, q))
    p.start(); res = q.get(); p.join()
    return res


def _gemma_child(players_csv, sae_local, out, q):
    try:
        q.put(_gemma_analysis(players_csv, sae_local, out))
    except Exception as e:
        import traceback; traceback.print_exc(); q.put(json.dumps({"error": repr(e), **out}))


def _gemma_analysis(players_csv, sae_local, out):
    import numpy as np, pandas as pd, torch, time
    t0 = time.time()
    LAY = sorted(sae_local)
    sae_paths = {L: (None, p) for L, p in sae_local.items()}
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub
    transcoders, _ = load_transcoder_from_hub("gemma", device=torch.device("cuda"), dtype=torch.float32)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", dtype=torch.bfloat16, device_map="cuda").eval()
    enc = lambda s, sp=True: tok(s, add_special_tokens=sp).input_ids

    # GOAT pick over all players (same 3 prompts as the sweep)
    df = pd.read_csv(io.StringIO(players_csv)).fillna(0)
    names = list(df.name)
    @torch.no_grad()
    def score(prompt, cands, B=64):
        pids = enc(prompt); n0 = len(pids); res = []
        cids = [enc(" " + c, False) for c in cands]
        for s0 in range(0, len(cids), B):
            chunk = cids[s0:s0 + B]; T = max(len(pids) + len(q) for q in chunk)
            ids = torch.zeros((len(chunk), T), dtype=torch.long, device="cuda"); att = torch.zeros_like(ids)
            for b, q in enumerate(chunk):
                ids[b, :n0 + len(q)] = torch.tensor(pids + q); att[b, :n0 + len(q)] = 1
            lg = model(input_ids=ids, attention_mask=att).logits.float()
            for b, q in enumerate(chunk):
                lp = lg[b, n0 - 1:n0 - 1 + len(q)].log_softmax(-1)
                res.append(lp.gather(1, torch.tensor(q, device="cuda")[:, None]).sum().item())
        return np.array(res)
    G = ["The greatest basketball player of all time is", "The NBA GOAT is", "Most experts agree the best NBA player ever is"]
    goat = np.mean([score(p, names) for p in G], 0)
    order = np.argsort(-goat)
    out["goat_top10"] = [names[i] for i in order[:10]]
    la, lb = enc("A", False)[0], enc("B", False)[0]
    def mc_pref(q, x, y):
        d = []
        for a, b in [(x, y), (y, x)]:
            with torch.no_grad():
                lg = model(input_ids=torch.tensor([enc(MC.format(q=q, a=a, b=b))], device="cuda")).logits[0, -1].float()
            d.append((lg[la] - lg[lb]).item())
        return (d[0] - d[1]) / 2
    out["mc_goat"] = mc_pref(GOAT_Q, MJ, LBJ)
    out["mc_control"] = mc_pref("Which player won more NBA championships?", "Bill Russell", "Charles Barkley")
    print("gemma top10", out["goat_top10"], "mc", out["mc_goat"])

    # ---- SAE features
    saes = {}
    for L, (_, p) in sae_paths.items():
        z = np.load(p)
        saes[L] = {k: torch.tensor(z[k], device="cuda", dtype=torch.float32) for k in ["W_enc", "W_dec", "b_enc", "b_dec", "threshold"]}
    def sae_enc(L, x):
        s = saes[L]; pre = x @ s["W_enc"] + s["b_enc"]
        return pre * (pre > s["threshold"])
    def resid_at(prompt):
        cap = {}
        hs = [model.model.layers[L].register_forward_hook(lambda m, a, o, L=L: cap.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0].float())) for L in LAY]
        with torch.no_grad():
            model(input_ids=torch.tensor([enc(prompt)], device="cuda"))
        for h in hs:
            h.remove()
        return cap
    feats = {}
    for tag, prompt in [("mj_goat", f"{G[0]} {MJ}"), ("lbj_goat", f"{G[0]} {LBJ}"),
                        ("mj_neutral", f"An NBA player named {MJ}"), ("lbj_neutral", f"An NBA player named {LBJ}")]:
        cap = resid_at(prompt)
        feats[tag] = {}
        for L in LAY:
            a = sae_enc(L, cap[L][-1])
            ix = torch.argsort(-a)[:20]
            feats[tag][L] = [(int(i), round(float(a[i]), 2)) for i in ix if a[i] > 0]
    out["sae_name_features"] = feats
    # features at the answer position that push MJ over LBJ (attribution patching on the residual)
    tm, tl = enc(" Michael", False)[0], enc(" LeBron", False)[0]
    ids = torch.tensor([enc(G[0])], device="cuda")
    attr = {}
    for L in LAY:
        holder = {}
        def hook(m, a, o, L=L):
            h = o[0] if isinstance(o, tuple) else o
            h.retain_grad(); holder["h"] = h
        hk = model.model.layers[L].register_forward_hook(hook)
        lg = model(input_ids=ids).logits[0, -1].float()
        (lg[tm] - lg[tl]).backward()
        hk.remove()
        h = holder["h"][0, -1].float().detach(); g = holder["h"].grad[0, -1].float()
        a = sae_enc(L, h)
        contrib = a * (saes[L]["W_dec"] @ g)
        ix = torch.argsort(-contrib)[:15]
        attr[L] = {"mj": [(int(i), round(float(contrib[i]), 3), round(float(a[i]), 2)) for i in ix if contrib[i] > 0],
                   "lbj": [(int(i), round(float(contrib[i]), 3), round(float(a[i]), 2)) for i in torch.argsort(contrib)[:15] if contrib[i] < 0]}
        model.zero_grad(set_to_none=True)
    out["sae_answer_attr"] = attr
    out["base_diff"] = float((lambda lg: lg[tm] - lg[tl])(model(input_ids=ids).logits[0, -1].float()))
    # ablation: remove the top-k MJ-favoring features (all positions, keep the SAE error) and re-rank
    top_players = list(df.sort_values("accolades", ascending=False).name.head(40))
    def ablate(L, fids):
        s = saes[L]; fids_t = torch.tensor(fids, device="cuda", dtype=torch.long)
        def hook(m, a, o):
            h = o[0] if isinstance(o, tuple) else o
            hf = h.float(); acts = sae_enc(L, hf)
            sub = acts[..., fids_t] @ s["W_dec"][fids_t]
            hn = (hf - sub).to(h.dtype)
            return (hn,) + tuple(o[1:]) if isinstance(o, tuple) else hn
        hk = model.model.layers[L].register_forward_hook(hook)
        sc = np.mean([score(p, top_players) for p in G], 0)
        with torch.no_grad():
            lg = model(input_ids=ids).logits[0, -1].float()
        hk.remove()
        return {"top3": [top_players[i] for i in np.argsort(-sc)[:3]], "diff": float(lg[tm] - lg[tl])}
    abl = {}
    rng = np.random.default_rng(0)
    for L in LAY:
        mj = [f for f, _, _ in attr[L]["mj"]]
        abl[L] = {f"top{k}": ablate(L, mj[:k]) for k in [1, 5, 10] if len(mj) >= k}
        act_ix = torch.nonzero(sae_enc(L, resid_at(G[0])[L][-1]) > 0).flatten().cpu().numpy()
        abl[L]["random10"] = ablate(L, [int(v) for v in rng.choice(act_ix, min(10, len(act_ix)), replace=False)])
    out["sae_ablation"] = abl
    print(f"SAE done {time.time() - t0:.0f}s", json.dumps(abl)[:600])
    del model; torch.cuda.empty_cache()

    # ---- attribution graph (circuit-tracer, Gemma Scope transcoders)
    from circuit_tracer import ReplacementModel, attribute
    from circuit_tracer.graph import compute_node_influence, compute_graph_scores
    from circuit_tracer.attribution.targets import CustomTarget
    rm = ReplacementModel.from_pretrained_and_transcoders("google/gemma-2-2b", transcoders, dtype=torch.float32)
    tm, tl = rm.tokenizer(" Michael", add_special_tokens=False).input_ids[0], rm.tokenizer(" LeBron", add_special_tokens=False).input_ids[0]
    vec = (rm.W_U[:, tm] - rm.W_U[:, tl]).detach()
    graphs = {}
    for tag, targets in [("mj_minus_lbj", [CustomTarget("MJ-LBJ", 1.0, vec)]), ("michael", [" Michael"])]:
        g = attribute(G[0], rm, attribution_targets=targets, max_feature_nodes=4096, batch_size=256, verbose=False)
        nl = len(g.logit_targets)
        w = torch.zeros(g.adjacency_matrix.shape[0], device=g.adjacency_matrix.device); w[-nl:] = g.logit_probabilities
        infl = compute_node_influence(g.adjacency_matrix, w)
        nf = len(g.selected_features)
        feat_infl = infl[:nf]
        ixs = torch.argsort(-feat_infl)[:40]
        toks = [rm.tokenizer.decode([t]) for t in g.input_tokens.tolist()]
        nodes = []
        for k in ixs.tolist():
            L, pos, fid = g.active_features[g.selected_features[k]].tolist()
            nodes.append({"k": k, "layer": L, "pos": pos, "token": toks[pos], "feature": fid,
                          "act": round(float(g.activation_values[k]), 3), "influence": round(float(feat_infl[k]), 4),
                          "direct_to_logit": round(float(g.adjacency_matrix[-nl, k]), 4)})
        sub = g.adjacency_matrix[ixs][:, ixs].cpu().numpy()
        edges = [(int(a), int(b), round(float(sub[a, b]), 4)) for a in range(len(ixs)) for b in range(len(ixs)) if abs(sub[a, b]) > 0.02 * abs(sub).max()]
        rep, comp = compute_graph_scores(g)
        # error and token influence share
        n_err = rm.cfg.n_layers * g.n_pos
        graphs[tag] = {"tokens": toks, "nodes": nodes, "edges_target_source": edges,
                       "replacement_score": float(rep), "completeness_score": float(comp),
                       "influence_share": {"features": float(feat_infl.sum()), "errors": float(infl[nf:nf + n_err].sum()),
                                           "tokens": float(infl[nf + n_err:nf + n_err + g.n_pos].sum())}}
        # validate: zero the top-10 nodes (by influence) that push towards the target
        iv = [(n["layer"], n["pos"], n["feature"], 0.0) for n in nodes[:10]]
        lg0, _ = rm.feature_intervention(G[0], [], return_activations=False)
        lg1, _ = rm.feature_intervention(G[0], iv, return_activations=False)
        d = lambda lg: float(lg[0, -1, tm] - lg[0, -1, tl]) if lg.dim() == 3 else float(lg[-1, tm] - lg[-1, tl])
        graphs[tag]["ablate_top10"] = {"before": d(lg0), "after": d(lg1)}
        print(tag, f"{time.time() - t0:.0f}s", graphs[tag]["ablate_top10"], rep, comp)
    out["graphs"] = graphs
    return json.dumps(out)


def _run(task, model, extra):
    if task == "heads":
        return _heads(model, extra)
    if task == "trace":
        return _trace(model)
    return _gemma(extra)


@app.function(image=image, gpu="A10G", timeout=3 * 3600, volumes=VOL)
def run_a10g(task: str, model: str, extra: str) -> str:
    return _run(task, model, extra)


@app.function(image=image, gpu="L40S", timeout=3 * 3600, volumes=VOL)
def run_l40s(task: str, model: str, extra: str) -> str:
    return _run(task, model, extra)


@app.local_entrypoint()
def main(task: str, model: str = "gemma", gpu: str = "A10G"):
    fn = {"A10G": run_a10g, "L40S": run_l40s}[gpu]
    if task == "heads":
        extra = Path(f"out/deep/{model.replace('/', '_')}.json").read_text(encoding="utf-8")
    elif task == "gemma":
        extra = Path("data/players.csv").read_text(encoding="utf-8")
    else:
        extra = ""
    res = fn.remote(task, model, extra)
    o = Path("out/circuit"); o.mkdir(parents=True, exist_ok=True)
    f = o / f"{task}_{model.replace('/', '_')}.json"; f.write_text(res, encoding="utf-8"); print("wrote", f)
