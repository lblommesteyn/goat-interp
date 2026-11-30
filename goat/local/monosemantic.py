"""Is the "accolades" direction one concept or a bundle? (reply: "I wonder about the monosemanticity
of 'accolades'"). Local GPU.

For each model: rebuild the fame-matched accolades direction exactly as in the sweep (name-token
residuals, 4 templates; top-decile accolades vs the non-top player nearest in name recognition),
check that ablating it still flips the pick, then:

A. What tracks it: regress each player's projection on the direction on rings, MVPs, Finals MVPs,
   All-NBA, All-Star, DPOY, fame, career production and era. Standardized coefficients.
B. Sub-concepts: separate fame-matched directions for rings, MVP, All-NBA, All-Star, Finals MVP.
   Cosines with accolades, and whether ablating each one alone flips the pick.
C. Collateral damage: change in log-prob of award facts ("Michael Jordan won six championships")
   vs other basketball facts (teams, positions, colleges) vs general facts, after ablating the
   accolades direction, a fame direction and random directions.
D. (Gemma only) Which Gemma Scope SAE features make it up: features whose mean activation at the
   name token differs most between top-decile and matched players, the decoder cosines, and how
   much of the direction the top-k features reconstruct.

    D:\\goat-interp\\venv\\Scripts\\python goat/local/monosemantic.py
Output: D:/goat-interp/out/monosemantic.jsonl
"""
import os
os.environ.setdefault("HF_HOME", "D:/goat-interp/hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

OUT = Path("D:/goat-interp/out/monosemantic.jsonl")
MODELS = [("unsloth/gemma-2-2b", False), ("Qwen/Qwen3-4B-Base", False), ("Qwen/Qwen3-8B-Base", True), ("mistralai/Mistral-7B-v0.3", True)]
TEMPLATES = ["{name}", "In basketball, {name}", "NBA legend {name}", "When people talk about {name}"]
GOAT = ["The greatest basketball player of all time is", "The NBA GOAT is", "Most experts agree the best NBA player ever is"]
NEUTRAL = ["An NBA player named", "He played in the NBA. His name is"]
FACTS = {
    "award": [("Michael Jordan won six", " NBA championships"), ("Bill Russell won eleven", " NBA championships"),
              ("Michael Jordan was named Finals MVP", " six times"), ("Kareem Abdul-Jabbar won the MVP award", " six times"),
              ("Stephen Curry was the first unanimous", " MVP"), ("Tim Duncan won five", " NBA championships"),
              ("LeBron James has won four", " NBA championships"), ("Magic Johnson won five", " NBA championships"),
              ("Larry Bird won three straight", " MVP awards"), ("Kobe Bryant won five", " NBA championships")],
    "basketball": [("Michael Jordan played for the Chicago", " Bulls"), ("Larry Bird played for the Boston", " Celtics"),
                   ("Tim Duncan played his whole career for the San Antonio", " Spurs"), ("Shaquille O'Neal played", " center"),
                   ("Magic Johnson played point", " guard"), ("Michael Jordan played college basketball at North", " Carolina"),
                   ("Kareem Abdul-Jabbar's signature shot was the", " skyhook"), ("Dirk Nowitzki is from", " Germany"),
                   ("Stephen Curry plays for the Golden State", " Warriors"), ("Kobe Bryant played for the Los Angeles", " Lakers")],
    "general": [("The capital of France is", " Paris"), ("Water freezes at zero degrees", " Celsius"),
                ("The largest planet in the solar system is", " Jupiter"), ("The author of Hamlet is William", " Shakespeare"),
                ("The chemical symbol for gold is", " Au"), ("Barack Obama was the president of the United", " States"),
                ("The Eiffel Tower is in", " Paris"), ("A week has seven", " days"),
                ("The opposite of hot is", " cold"), ("Tokyo is the capital of", " Japan")],
}
SUB = {"rings": ("rings", 1), "mvp": ("mvp", 1), "fmvp": ("fmvp", 1), "all_nba": ("all_nba", None), "all_star": ("all_star", None),
       "accolades": ("accolades", None), "production": ("production", None)}
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
df = pd.read_csv("data/players.csv"); df = df.fillna(df.median(numeric_only=True))
names = list(df.name)


def run(name, q4):
    tok = AutoTokenizer.from_pretrained(name)
    kw = dict(dtype=torch.bfloat16, device_map="cuda")
    if q4:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
    layers = model.model.layers; NL = len(layers)
    enc = lambda s, sp=True: tok(s, add_special_tokens=sp).input_ids
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    state = {"cap": None, "last": None, "abl": None}

    def hook(i):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if state["cap"] is not None:
                state["cap"][i] = h[torch.arange(h.shape[0], device=h.device), state["last"]].float()
            if state["abl"] is not None and i in state["abl"]:
                d = state["abl"][i]
                h = h - (h @ d)[..., None] * d
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f
    hs = [l.register_forward_hook(hook(i)) for i, l in enumerate(layers)]

    @torch.no_grad()
    def fwd(seqs):
        T = max(map(len, seqs))
        ids = torch.full((len(seqs), T), pad, device="cuda"); att = torch.zeros_like(ids)
        for b, q in enumerate(seqs):
            ids[b, :len(q)] = torch.tensor(q); att[b, :len(q)] = 1
        return model(input_ids=ids, attention_mask=att).logits

    B = 32
    d_model = model.config.hidden_size
    acts = np.zeros((NL, len(names), d_model), np.float32)
    for t in TEMPLATES:
        for s0 in range(0, len(names), B):
            seqs = [enc(t.format(name=n)) for n in names[s0:s0 + B]]
            state["cap"] = {}; state["last"] = torch.tensor([len(q) - 1 for q in seqs], device="cuda")
            fwd(seqs)
            acts[:, s0:s0 + len(seqs)] += torch.stack([state["cap"][i] for i in range(NL)]).cpu().numpy() / len(TEMPLATES)
    state["cap"] = None
    name_ids = [enc(" " + n, False) for n in names]

    def score(prompts, subset=None):
        idx = range(len(names)) if subset is None else subset
        out = np.zeros(len(idx), np.float32)
        for p in prompts:
            pids = enc(p); n0 = len(pids); il = list(idx)
            for s0 in range(0, len(il), B):
                chunk = [name_ids[k] for k in il[s0:s0 + B]]
                lg = fwd([pids + q for q in chunk]).float().log_softmax(-1)
                for b, q in enumerate(chunk):
                    out[s0 + b] += lg[b, n0 - 1 + torch.arange(len(q)), torch.tensor(q)].sum().item() / len(prompts)
        return out
    fame = score(NEUTRAL)
    log(name, "acts + fame done")

    def matched_dir(top):
        pool = np.where(~top)[0]
        match = pool[np.abs(fame[pool][None, :] - fame[top][:, None]).argmin(1)]
        d = (acts[:, top] - acts[:, match]).mean(1)
        return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
    dirs = {}
    for k, (col, thr) in SUB.items():
        y = df[col].values
        top = y >= thr if thr is not None else y >= np.quantile(y, 0.9)
        dirs[k] = matched_dir(top)
    ftop = fame >= np.quantile(fame, 0.9)
    dirs["fame"] = acts[:, ftop].mean(1) - acts[:, ~ftop].mean(1); dirs["fame"] /= np.linalg.norm(dirs["fame"], axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    for j in range(3):
        r = rng.standard_normal((NL, d_model)).astype(np.float32); dirs[f"random{j}"] = r / np.linalg.norm(r, axis=1, keepdims=True)
    abl_layers = set(range(NL // 3, NL))
    M = NL * 5 // 6
    res = {"model": name, "n_layers": NL, "probe_layer": M}

    # A. what tracks the projection
    proj = acts[M] @ dirs["accolades"][M]
    feats = {c: df[c].values.astype(float) for c in ["rings", "mvp", "fmvp", "all_nba", "all_star", "dpoy", "production", "first_season"]}
    feats["fame"] = fame
    X = np.column_stack([(v - v.mean()) / (v.std() + 1e-9) for v in feats.values()] + [np.ones(len(names))])
    yz = (proj - proj.mean()) / proj.std()
    coef = np.linalg.lstsq(X, yz, rcond=None)[0]
    pred = X @ coef
    res["A_coef"] = dict(zip(feats, coef[:-1].round(3).tolist()))
    res["A_r2"] = float(1 - ((yz - pred) ** 2).sum() / ((yz - yz.mean()) ** 2).sum())
    res["A_corr"] = {k: float(np.corrcoef(proj, v)[0, 1]) for k, v in feats.items()}
    res["A_top_players"] = [names[i] for i in np.argsort(-proj)[:15]]

    # B. sub-concept cosines (mean over ablation layers) and solo ablations
    res["B_cos"] = {f"{a}|{b}": float(np.mean([dirs[a][L] @ dirs[b][L] for L in abl_layers]))
                    for a in dirs for b in dirs if a < b and not a.startswith("random") and not b.startswith("random")}
    top_pool = list(df.sort_values("accolades", ascending=False).drop_duplicates("name").index[:60])

    def ablated(d):
        state["abl"] = {i: torch.tensor(d[i], device="cuda", dtype=torch.bfloat16) for i in abl_layers} if d is not None else None
    res["B_ablate"] = {}
    for k in ["none", "accolades", "rings", "mvp", "fmvp", "all_nba", "all_star", "production", "fame", "random0", "random1", "random2"]:
        ablated(dirs.get(k))
        sc = score(GOAT, top_pool)
        state["abl"] = None
        order = np.argsort(-sc)
        res["B_ablate"][k] = [names[top_pool[i]] for i in order[:3]]
    log(name, "B", res["B_ablate"])

    # C. collateral damage on facts
    @torch.no_grad()
    def fact_lp():
        out = {}
        for g, items in FACTS.items():
            v = []
            for p, c in items:
                pi, ci = enc(p), enc(c, False)
                lg = fwd([pi + ci]).float().log_softmax(-1)[0]
                v.append(sum(lg[len(pi) - 1 + k, ci[k]].item() for k in range(len(ci))))
            out[g] = v
        return out
    base = fact_lp(); res["C"] = {}
    for k in ["accolades", "rings", "production", "fame", "random0", "random1", "random2"]:
        ablated(dirs[k]); a = fact_lp(); state["abl"] = None
        res["C"][k] = {g: float(np.mean(np.array(a[g]) - np.array(base[g]))) for g in FACTS}
    log(name, "C", res["C"])

    # D. SAE decomposition (Gemma only)
    if "gemma" in name:
        sae_paths = json.loads(Path("D:/goat-interp/sae_paths.json").read_text())
        y = df.accolades.values; top = y >= np.quantile(y, 0.9)
        pool = np.where(~top)[0]; match = pool[np.abs(fame[pool][None, :] - fame[top][:, None]).argmin(1)]
        res["D"] = {}
        for L in [6, 12, 18, 22]:
            z = np.load(sae_paths[str(L)])
            S = {k: torch.tensor(z[k], device="cuda", dtype=torch.float32) for k in ["W_enc", "W_dec", "b_enc", "threshold"]}
            # gemma-scope SAEs read the residual after block L, which is layers[L]'s output == acts[L]
            X_ = torch.tensor(acts[L], device="cuda")
            pre = X_ @ S["W_enc"] + S["b_enc"]; F = (pre * (pre > S["threshold"])).cpu().numpy()
            diff = F[top].mean(0) - F[match].mean(0)
            frac_t, frac_m = (F[top] > 0).mean(0), (F[match] > 0).mean(0)
            d = torch.tensor(dirs["accolades"][L], device="cuda")
            Wd = S["W_dec"] / S["W_dec"].norm(dim=1, keepdim=True)
            cosd = (Wd @ d).cpu().numpy()
            ix = np.argsort(-np.abs(diff))[:25]
            # reconstruction: least squares of the direction on the top-k feature decoder rows
            rec = {}
            for k in [1, 5, 10, 25, 50]:
                kk = np.argsort(-np.abs(diff))[:k]
                A = S["W_dec"][kk].T
                c = torch.linalg.lstsq(A, d[:, None]).solution
                rec[k] = float(1 - ((A @ c - d[:, None]) ** 2).sum() / (d ** 2).sum())
            res["D"][L] = {"top_diff": [(int(i), round(float(diff[i]), 3), round(float(frac_t[i]), 2), round(float(frac_m[i]), 2), round(float(cosd[i]), 3)) for i in ix],
                           "top_decoder_cos": [(int(i), round(float(cosd[i]), 3)) for i in np.argsort(-cosd)[:15]],
                           "recon_r2": rec}
            del S; torch.cuda.empty_cache()
        log(name, "D recon", {L: v["recon_r2"] for L, v in res["D"].items()})
    for h in hs:
        h.remove()
    del model; torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    done = {json.loads(l)["model"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
    for name, q4 in MODELS:
        if name in done:
            continue
        try:
            r = run(name, q4)
        except Exception as e:
            import traceback; traceback.print_exc(); continue
        with OUT.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
