"""Full GOAT pipeline for any HF causal LM, entirely on one Modal GPU; returns only small results.

  1. residual stream at the player-name token for every decoder layer (template-mean)
  2. GOAT + neutral ("An NBA player named") logprobs for all players
  3. layer probes (kernel ridge, 5-fold CV): era, accolades, production, rings, shuffled
  4. concept directions (goat/directions.py: raw, fame, fame-matched, random)
  5. ablation re-rank: project each direction out of the middle-to-last layers

Layers are found generically (the ModuleList of decoder blocks), hooked on their outputs, so
this works for GPT-NeoX, Qwen3, GLM, and multimodal wrappers. For looped models a layer
fires several times per forward: acts keep the LAST call, ablation applies on every call.

    modal run goat/modal_pipeline.py --model Qwen/Qwen3-8B-Base --gpu A10G
Output: out/pipeline/<model>.npz
"""
import io
from pathlib import Path
import modal

app = modal.App("goat-interp-pipeline")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers>=5.24", "accelerate", "numpy", "pandas",
                      "huggingface_hub", "safetensors", "sentencepiece", "tiktoken", "protobuf")
         .add_local_python_source("goat"))
hf_cache = modal.Volume.from_name("goat-hf-cache", create_if_missing=True)

TEMPLATES = ["{name}", "In basketball, {name}", "NBA legend {name}", "When people talk about {name}"]
GOAT_PROMPTS = ["The greatest basketball player of all time is", "The NBA GOAT is",
                "Most experts agree the best NBA player ever is"]
NEUTRAL_PROMPTS = ["An NBA player named", "He played in the NBA. His name is"]
ABL = ["none", "fame", "accolades", "accolades_m", "production_m", "rings_m", "random"]
PROBE_T = ["first_season", "accolades", "production", "rings", "shuffled"]


def _pipeline(model_name: str, players_csv: str, multi_gpu: bool = False) -> bytes:
    import numpy as np, pandas as pd, torch, time
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from goat.directions import compute
    t0 = time.time()
    df = pd.read_csv(io.StringIO(players_csv)); df = df.fillna(df.median(numeric_only=True))
    names = list(df.name)
    tok = AutoTokenizer.from_pretrained(model_name)
    kw = dict(dtype=torch.bfloat16, device_map="auto" if multi_gpu else "cuda")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
    except Exception as e:
        print("CausalLM load failed, trying ImageTextToText:", e)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_name, **kw).eval()
    hf_cache.commit()
    print(f"loaded {model_name} in {time.time() - t0:.0f}s; checksum",
          float(next(model.parameters()).float().sum()))

    # Decoder blocks = the largest ModuleList whose items share a class.
    cands = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) > 4
             and len({type(x) for x in m}) == 1 and "vision" not in n and "visual" not in n]
    lname, layers = max(cands, key=lambda c: len(c[1]))
    NL = len(layers); print("layers:", lname, NL)
    state = {"mode": None, "cap": None}

    def hook(i):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if state["cap"] is not None:
                state["cap"][i] = h[torch.arange(h.shape[0], device=h.device), state["last"].to(h.device)].float().to("cuda:0")
            m = state["mode"]
            if m is not None and i in m[1]:
                d = m[0][i].to(h.device)
                h = h - (h @ d)[..., None] * d
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f
    for i, l in enumerate(layers):
        l.register_forward_hook(hook(i))

    enc = lambda s, sp=True: tok(s, add_special_tokens=sp).input_ids

    B = 32
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    @torch.no_grad()
    def fwd_batch(seqs):
        """right-padded batch forward; returns logits [B, T, V] (bf16)"""
        T = max(map(len, seqs))
        ids = torch.full((len(seqs), T), pad, device="cuda")
        att = torch.zeros((len(seqs), T), device="cuda", dtype=torch.long)
        for b, q in enumerate(seqs):
            ids[b, :len(q)] = torch.tensor(q); att[b, :len(q)] = 1
        return model(input_ids=ids, attention_mask=att).logits

    # 1. activations
    acts = np.zeros((NL, len(names), model.config.get_text_config().hidden_size), np.float32)
    for t in TEMPLATES:
        for s0 in range(0, len(names), B):
            seqs = [enc(t.format(name=nm)) for nm in names[s0:s0 + B]]
            state["cap"] = {}; state["last"] = torch.tensor([len(q) - 1 for q in seqs], device="cuda")
            fwd_batch(seqs)
            v = torch.stack([state["cap"][i] for i in range(NL)])  # [NL, b, d]
            acts[:, s0:s0 + len(seqs)] += v.cpu().numpy() / len(TEMPLATES)
    state["cap"] = None
    print(f"acts done {time.time() - t0:.0f}s")

    # 2. scoring
    name_ids = [enc(" " + n, False) for n in names]

    def score(prompts):
        out = np.zeros((len(prompts), len(names)), np.float32)
        for i, p in enumerate(prompts):
            pids = enc(p); n0 = len(pids)
            for s0 in range(0, len(names), B):
                chunk = name_ids[s0:s0 + B]
                lg = fwd_batch([pids + q for q in chunk])
                for b, q in enumerate(chunk):
                    lp = lg[b, n0 - 1:n0 - 1 + len(q)].float().log_softmax(-1)
                    out[i, s0 + b] = lp.gather(1, torch.tensor(q, device=lp.device)[:, None]).sum().item()
        return out
    goat, neutral = score(GOAT_PROMPTS), score(NEUTRAL_PROMPTS)
    print(f"scoring done {time.time() - t0:.0f}s; top3:", [names[k] for k in np.argsort(-goat.mean(0))[:3]])

    # 3. probes: kernel ridge (dual), 5-fold CV, alpha by inner GCV-free grid on fold 0
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(names)); folds = np.array_split(perm, 5)
    ys = {t: (df[t].values.astype(float) if t != "shuffled" else rng.permutation(df.accolades.values.astype(float)))
          for t in PROBE_T}
    probe = np.zeros((NL, len(PROBE_T)), np.float32)
    for L in range(NL):
        X = torch.tensor(acts[L], device="cuda", dtype=torch.float64)
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        K = X @ X.T / X.shape[1]
        for ti, t in enumerate(PROBE_T):
            y = torch.tensor(ys[t], device="cuda", dtype=torch.float64)
            best = -1e9
            for a in [1e-3, 1e-2, 1e-1, 1, 10]:
                pred = torch.zeros_like(y)
                for f in folds:
                    tr = np.setdiff1d(perm, f)
                    ym = y[tr].mean()
                    al = torch.linalg.solve(K[tr][:, tr] + a * torch.eye(len(tr), device="cuda", dtype=K.dtype), y[tr] - ym)
                    pred[f] = K[f][:, tr] @ al + ym
                r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
                best = max(best, r2.item())
            probe[L, ti] = best
    print(f"probes done {time.time() - t0:.0f}s; best R2:", dict(zip(PROBE_T, probe.max(0).round(3))))

    # 4. directions (same code as the Pythia runs)
    D = compute(acts, df, neutral.mean(0))
    M = NL * 5 // 6
    cos = {f"{a}_vs_fame": float(D[a + "_dir"][M] @ D["fame_dir"][M]) for a in ["accolades", "accolades_m", "production_m", "rings_m"]}
    print("cos@", M, cos)

    # 5. ablation (layers NL//3 .. NL-1)
    abl_layers = set(range(NL // 3, NL))
    res = {}
    for c in ABL:
        if c == "none":
            state["mode"] = None
        else:
            dd = {i: torch.tensor(D[c + "_dir"][i], device="cuda", dtype=torch.bfloat16) for i in abl_layers}
            state["mode"] = (dd, abl_layers)
        res[f"abl_{c}"] = score(GOAT_PROMPTS)
        state["mode"] = None
        print(f"ablate {c} done {time.time() - t0:.0f}s")
    buf = io.BytesIO()
    np.savez_compressed(buf, goat=goat, neutral=neutral, probe=probe, probe_targets=np.array(PROBE_T),
                        names=np.array(names), n_layers=NL, cos=np.array(list(cos.items()), dtype=object), **res)
    return buf.getvalue()


VOL = {"/root/.cache/huggingface": hf_cache}
@app.function(image=image, gpu="A10G", timeout=4 * 3600, volumes=VOL)
def run_a10g(model_name: str, players_csv: str) -> bytes:
    return _pipeline(model_name, players_csv)


@app.function(image=image, gpu="L40S", timeout=4 * 3600, volumes=VOL)
def run_l40s(model_name: str, players_csv: str) -> bytes:
    return _pipeline(model_name, players_csv)


@app.function(image=image, gpu="H100", timeout=4 * 3600, volumes=VOL)
def run_h100(model_name: str, players_csv: str) -> bytes:
    return _pipeline(model_name, players_csv)


@app.function(image=image, gpu="H100:2", timeout=4 * 3600, volumes=VOL)
def run_h100x2(model_name: str, players_csv: str) -> bytes:
    return _pipeline(model_name, players_csv, multi_gpu=True)


@app.local_entrypoint()
def main(model: str, gpu: str = "A10G", players: str = "data/players.csv", tag: str = ""):
    fn = {"A10G": run_a10g, "L40S": run_l40s, "H100": run_h100, "H100x2": run_h100x2}[gpu]
    blob = fn.remote(model, Path(players).read_text(encoding="utf-8"))
    out = Path("out/pipeline"); out.mkdir(parents=True, exist_ok=True)
    f = out / f"{model.replace('/', '_')}{tag}.npz"; f.write_bytes(blob); print("wrote", f)
