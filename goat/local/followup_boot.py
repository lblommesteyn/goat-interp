"""Follow-up: error bars on the accolades ablation, and does the direction generalize past basketball.

boot   : rebuild the fame-matched accolades direction on 20 random 80% subsamples of players,
         ablate each (layers NL//3..), record top-1 among the 60 most-decorated and MJ-LBJ gap.
         Same for 20 random directions as the control.
athlete: project other sports' legends and role players onto the basketball accolades direction
         (probe layer), z-scored against the NBA players. If Gretzky / Federer / Ali sit high and
         journeymen low, the direction is a general "decorated great" concept.

    D:\\goat-interp\\venv\\Scripts\\python goat/local/followup_boot.py
Output: D:/goat-interp/out/followup_boot.jsonl
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("HF_HOME", "D:/goat-interp/hf")
import json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

OUT = Path("D:/goat-interp/out/followup_boot.jsonl")
MODELS = [("unsloth/gemma-2-2b", False), ("Qwen/Qwen3-4B-Base", False), ("Qwen/Qwen2.5-7B", True),
          ("Qwen/Qwen3-8B-Base", True), ("mistralai/Mistral-7B-v0.3", True)]
TEMPLATES = ["{name}", "In basketball, {name}", "NBA legend {name}", "When people talk about {name}"]
ATH_T = ["{name}", "When people talk about {name}"]
ATHLETES = {"legend": ["Wayne Gretzky", "Roger Federer", "Serena Williams", "Muhammad Ali", "Babe Ruth", "Tom Brady",
                       "Pele", "Lionel Messi", "Tiger Woods", "Usain Bolt", "Michael Phelps", "Jack Nicklaus"],
            "modern_star": ["Alex Ovechkin", "Novak Djokovic", "Patrick Mahomes", "Shohei Ohtani", "Erling Haaland", "Connor McDavid"],
            "journeyman": ["Brian Boucher", "Jeff Francoeur", "Ryan Fitzpatrick", "Kevin Kisner", "Jozy Altidore", "Sam Querrey"]}
GOAT = ["The greatest basketball player of all time is", "The NBA GOAT is", "Most experts agree the best NBA player ever is"]
NEUTRAL = ["An NBA player named", "He played in the NBA. His name is"]
NBOOT = 20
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

    B = 16
    d_model = model.config.hidden_size

    def get_acts(nlist, templates):
        a = np.zeros((NL, len(nlist), d_model), np.float32)
        for t in templates:
            for s0 in range(0, len(nlist), B):
                seqs = [enc(t.format(name=n)) for n in nlist[s0:s0 + B]]
                state["cap"] = {}; state["last"] = torch.tensor([len(q) - 1 for q in seqs], device="cuda")
                fwd(seqs)
                a[:, s0:s0 + len(seqs)] += torch.stack([state["cap"][i] for i in range(NL)]).cpu().numpy() / len(templates)
        state["cap"] = None
        return a
    acts = get_acts(names, TEMPLATES)
    name_ids = [enc(" " + n, False) for n in names]

    def score(prompts, idx):
        out = np.zeros(len(idx), np.float32)
        for p in prompts:
            pids = enc(p); n0 = len(pids)
            for s0 in range(0, len(idx), B):
                chunk = [name_ids[k] for k in idx[s0:s0 + B]]
                lg = fwd([pids + q for q in chunk]).float().log_softmax(-1)
                for b, q in enumerate(chunk):
                    out[s0 + b] += lg[b, n0 - 1 + torch.arange(len(q)), torch.tensor(q)].sum().item() / len(prompts)
        return out
    fame = score(NEUTRAL, list(range(len(names))))
    log(name, "acts + fame done")

    acc = df.accolades.values
    def matched_dir(sub):
        top = sub[acc[sub] >= np.quantile(acc[sub], 0.9)]; pool = np.setdiff1d(sub, top)
        match = pool[np.abs(fame[pool][None, :] - fame[top][:, None]).argmin(1)]
        d = (acts[:, top] - acts[:, match]).mean(1)
        return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
    abl_layers = set(range(NL // 3, NL)); M = NL * 5 // 6
    top_pool = list(df.sort_values("accolades", ascending=False).drop_duplicates("name").index[:60])
    mj, lbj = top_pool.index(names.index("Michael Jordan")), top_pool.index(names.index("LeBron James"))

    def ablate_eval(d):
        state["abl"] = {i: torch.tensor(d[i], device="cuda", dtype=torch.bfloat16) for i in abl_layers} if d is not None else None
        sc = score(GOAT, top_pool); state["abl"] = None
        return {"top": names[top_pool[int(np.argmax(sc))]], "gap": float(sc[mj] - sc[lbj])}
    rng = np.random.default_rng(0)
    res = {"model": name, "none": ablate_eval(None), "boot": [], "random": []}
    full = matched_dir(np.arange(len(names)))
    res["full"] = ablate_eval(full)
    cos = []
    for b in range(NBOOT):
        sub = rng.choice(len(names), int(0.8 * len(names)), replace=False)
        d = matched_dir(sub); cos.append(float(np.mean([d[L] @ full[L] for L in abl_layers])))
        res["boot"].append(ablate_eval(d))
        r = rng.standard_normal((NL, d_model)).astype(np.float32); r /= np.linalg.norm(r, axis=1, keepdims=True)
        res["random"].append(ablate_eval(r))
    res["boot_cos_to_full"] = cos
    log(name, "full", res["full"], "boot LBJ#1", sum(x["top"] == "LeBron James" for x in res["boot"]), "/", NBOOT,
        "random LBJ#1", sum(x["top"] == "LeBron James" for x in res["random"]))

    # athletes on the basketball accolades direction
    pn = acts[M] @ full[M]; mu, sd = pn.mean(), pn.std()
    allath = [n for g in ATHLETES.values() for n in g]
    aa = get_acts(allath, ATH_T)
    pa = (aa[M] @ full[M] - mu) / sd
    # NBA reference computed with the same templates, so the comparison is fair
    ref_names = ["Michael Jordan", "LeBron James", "Bill Russell", "Kobe Bryant", "Brian Scalabrine", "Kwame Brown"]
    ra = get_acts(ref_names, ATH_T); pr = (ra[M] @ full[M] - mu) / sd
    res["athletes"] = {g: {n: float(pa[allath.index(n)]) for n in lst} for g, lst in ATHLETES.items()}
    res["nba_ref_same_templates"] = dict(zip(ref_names, pr.astype(float).tolist()))
    log(name, "athlete z means", {g: round(float(np.mean(list(v.values()))), 2) for g, v in res["athletes"].items()},
        res["nba_ref_same_templates"])
    for h in hs: h.remove()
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
            log("FAILED", name, repr(e)[:300]); continue
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
