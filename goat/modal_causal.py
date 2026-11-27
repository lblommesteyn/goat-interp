"""Causal experiments on Pythia (final checkpoint), all in one Modal job.

1. Fame control: log p(name | neutral prompt) and name token count, so GOAT preference can be
   measured as PMI = log p(name | GOAT prompt) - log p(name | neutral prompt).
2. Steering: head-to-head "{A} or {B}?" prompts among the top-N accolade players. Add
   alpha*sigma*dir at layer L at A's last name token; measure shift in log p(A) - log p(B).
3. Ablation: project a concept direction out of the residual stream at layers L0..L1 at every
   position, re-score every player on the GOAT prompts, re-rank.

    modal run goat/modal_causal.py
Output: out/causal.npz
"""
import io, csv, itertools
from pathlib import Path
import modal

app = modal.App("goat-interp-causal")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.6.0", "transformers>=4.46", "accelerate", "numpy", "huggingface_hub")
hf_cache = modal.Volume.from_name("goat-hf-cache", create_if_missing=True)

REV = "step143000"
GOAT_PROMPTS = [
    "The greatest basketball player of all time is",
    "The NBA GOAT is",
    "Most experts agree the best NBA player ever is",
]
NEUTRAL_PROMPTS = ["An NBA player named", "He played in the NBA. His name is"]
H2H = "Q: Who is the greatest basketball player of all time, {a} or {b}?\nA:"
STEER_LS = [12, 20]
ABL_LAYERS = list(range(8, 25))
STEER_CONCEPTS = ["acc_only", "prod_only", "rings", "random"]
ALPHAS = [-8, -4, -2, 2, 4, 8]
ABL_CONCEPTS = ["none", "rings", "accolades", "acc_only", "prod_only", "random"]


@app.function(image=image, gpu="A10G", timeout=3 * 3600, volumes={"/root/.cache/huggingface": hf_cache})
def run(names: list[str], top: list[str], dirs_blob: bytes, MODEL: str, steer: bool, abl_concepts: list[str]) -> bytes:
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download, HfApi
    sha = {b.name: b.target_commit for b in HfApi().list_repo_refs(MODEL).branches}[REV]
    path = snapshot_download(MODEL, revision=sha, allow_patterns=["*.json", "*.safetensors"])
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()
    print("param checksum", float(next(model.parameters()).float().sum()))
    hf_cache.commit()
    D = np.load(io.BytesIO(dirs_blob))
    dirs = {k[:-4]: torch.tensor(D[k], dtype=torch.float16).cuda() for k in D.files if k.endswith("_dir")}
    sig = {k[:-6]: D[k] for k in D.files if k.endswith("_sigma")}
    layers = model.gpt_neox.layers  # hidden_states[L] == output of layers[L-1]
    ABL_LAYERS = list(range(len(layers) // 3, len(layers) + 1))  # 1.4b: 8..24

    state = {"mode": None}

    def make_hook(L):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            m = state["mode"]
            if m and m[0] == "steer":
                _, c, a, SL, pos = m
                if L == SL:  # norm-matched: every concept uses the accolades sigma at that layer
                    h[:, pos] += a * float(sig["accolades"][L]) * dirs[c][L]
            elif m and m[0] == "ablate" and L in ABL_LAYERS:
                d = dirs[m[1]][L]
                h -= (h @ d)[..., None] * d
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook
    for L in range(1, len(layers) + 1):
        layers[L - 1].register_forward_hook(make_hook(L))

    @torch.no_grad()
    def cont_lp(prefix_ids, cont_ids):
        ids = torch.tensor([prefix_ids + cont_ids]).cuda()
        lp = model(ids).logits[0, :-1].float().log_softmax(-1)
        n = len(prefix_ids)
        return lp[n - 1:].gather(1, ids[0, n:, None]).sum().item()

    def score_all(prompts):
        out = np.zeros((len(prompts), len(names)), np.float32)
        for i, p in enumerate(prompts):
            pids = tok(p).input_ids
            for j, nm in enumerate(names):
                out[i, j] = cont_lp(pids, tok(" " + nm).input_ids)
        return out

    res = {}
    # 1. fame control
    state["mode"] = None
    res["goat_lp"] = score_all(GOAT_PROMPTS)
    res["neutral_lp"] = score_all(NEUTRAL_PROMPTS)
    res["n_tokens"] = np.array([len(tok(" " + n).input_ids) for n in names])
    print("fame control done")

    # 2. steering on head-to-head pairs (both orders)
    pairs = list(itertools.permutations(top, 2))
    def h2h(a, b, mode):
        prefix = H2H.format(a=a, b=b)
        pids = tok(prefix).input_ids
        a_end = len(tok(prefix.split(" or ")[0]).input_ids) - 1  # last token of A in the question
        if mode:
            mode = mode + (a_end,)
        state["mode"] = mode
        r = cont_lp(pids, tok(" " + a).input_ids) - cont_lp(pids, tok(" " + b).input_ids)
        state["mode"] = None
        return r
    base = np.array([h2h(a, b, None) for a, b in pairs], np.float32)
    res["h2h_pairs"] = np.array([f"{a}|{b}" for a, b in pairs])
    res["h2h_base"] = base
    for SL in (STEER_LS if steer else []):
        for c in STEER_CONCEPTS:
            k = f"h2h_L{SL}_{c}"
            res[k] = np.array([[h2h(a, b, ("steer", c, al, SL)) for a, b in pairs] for al in ALPHAS], np.float32)
            print("steer", k, "mean shift", (res[k] - base).mean(1).round(3))
    res["alphas"] = np.array(ALPHAS)

    # 3. ablation re-rank
    for c in abl_concepts:
        state["mode"] = None if c == "none" else ("ablate", c)
        res[f"abl_{c}"] = score_all(GOAT_PROMPTS)
        res[f"ablneutral_{c}"] = score_all(NEUTRAL_PROMPTS[:1])
        print("ablate", c, "done")
    state["mode"] = None
    buf = io.BytesIO(); np.savez_compressed(buf, **res); return buf.getvalue()


@app.local_entrypoint()
def main(players: str = "data/players.csv", dirs: str = "out/directions.npz", topn: int = 20,
         model: str = "EleutherAI/pythia-1.4b-deduped", steer: bool = False,
         abl: str = "none,fame,accolades,accolades_m,production_m,rings_m,random", out: str = "out/causal_v3.npz"):
    rows = list(csv.DictReader(open(players, encoding="utf-8")))
    names = [r["name"] for r in rows]
    top = [r["name"] for r in sorted(rows, key=lambda r: -float(r["accolades"]))[:topn]]
    blob = run.remote(names, top, Path(dirs).read_bytes(), model, steer, abl.split(","))
    Path(out).write_bytes(blob); print("wrote", out)
