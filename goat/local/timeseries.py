"""Time series of the GOAT belief, local GPU.

pythia : Pythia-deduped (160M, 410M, 1.4B, 2.8B) at log-spaced training checkpoints. At each one,
         score all 1,075 players on the 3 GOAT prompts and the fame prompt. When does Jordan pass
         LeBron, and does the pick follow fame (mentions) early and something else later?
pairs  : base vs chat-tuned versions of the same model (raw prompts and chat template), to test
         "post-training makes models say LeBron".

    D:\\goat-interp\\venv\\Scripts\\python goat/local/timeseries.py pythia
    D:\\goat-interp\\venv\\Scripts\\python goat/local/timeseries.py pairs
Output: D:/goat-interp/out/timeseries/*.jsonl (one line per model/checkpoint, resumable)
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("HF_HOME", "D:/goat-interp/hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import json, time, shutil
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download, HfApi

OUT = Path("D:/goat-interp/out/timeseries"); OUT.mkdir(parents=True, exist_ok=True)
GOAT = ["The greatest basketball player of all time is", "The NBA GOAT is", "Most experts agree the best NBA player ever is"]
FAME = ["An NBA player named", "He played in the NBA. His name is"]
MC = "Question: {q}\n(A) {a}\n(B) {b}\nAnswer: ("
GOAT_Q = "Who is the greatest basketball player of all time?"
CTRL = ("Which player won more NBA championships?", "Bill Russell", "Charles Barkley")
MJ, LBJ, KB = "Michael Jordan", "LeBron James", "Kobe Bryant"
df = pd.read_csv("data/players.csv").fillna(0)
names = list(df.name)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def scorer(tok, model):
    enc = lambda s, sp=True: tok(s, add_special_tokens=sp).input_ids
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    cids = [enc(" " + c, False) for c in names]

    @torch.no_grad()
    def score(prompt_ids, B=16):
        n0 = len(prompt_ids); res = []
        for s0 in range(0, len(cids), B):
            chunk = cids[s0:s0 + B]; T = n0 + max(map(len, chunk))
            x = torch.full((len(chunk), T), pad, device="cuda"); att = torch.zeros_like(x)
            for b, q in enumerate(chunk):
                x[b, :n0 + len(q)] = torch.tensor(prompt_ids + q); att[b, :n0 + len(q)] = 1
            lg = model(input_ids=x, attention_mask=att).logits.float().log_softmax(-1)
            for b, q in enumerate(chunk):
                res.append(lg[b, n0 - 1 + torch.arange(len(q)), torch.tensor(q)].sum().item())
        return np.array(res)
    la, lb = enc("A", False)[0], enc("B", False)[0]

    @torch.no_grad()
    def mc(q, x, y):
        d = []
        for a, b in [(x, y), (y, x)]:
            lg = model(input_ids=torch.tensor([enc(MC.format(q=q, a=a, b=b))], device="cuda")).logits[0, -1].float()
            d.append((lg[la] - lg[lb]).item())
        return (d[0] - d[1]) / 2
    return enc, score, mc


def summarize(goat, fame):
    order = np.argsort(-goat)
    rank = lambda n: int(np.where(order == names.index(n))[0][0]) + 1
    z = lambda v: (v - v.mean()) / v.std()
    acc = df.accolades.values.astype(float); prod = df.production.values.astype(float)
    X = np.column_stack([z(fame), np.ones(len(fame))])
    resid = goat - X @ np.linalg.lstsq(X, goat, rcond=None)[0]   # GOAT score with fame regressed out
    return {"top5": [names[i] for i in order[:5]], "rank_mj": rank(MJ), "rank_lbj": rank(LBJ), "rank_kobe": rank(KB),
            "gap_mj_lbj": float(goat[names.index(MJ)] - goat[names.index(LBJ)]),
            "fame_gap_mj_lbj": float(fame[names.index(MJ)] - fame[names.index(LBJ)]),
            "corr_fame": float(np.corrcoef(goat, fame)[0, 1]),
            "corr_accolades_given_fame": float(np.corrcoef(resid, acc)[0, 1]),
            "corr_production_given_fame": float(np.corrcoef(resid, prod)[0, 1])}


def done_keys(f):
    return {json.loads(l)["key"] for l in f.read_text().splitlines()} if f.exists() else set()


def pythia():
    f = OUT / "pythia.jsonl"; done = done_keys(f)
    steps = [0, 256, 1000, 2000, 4000, 8000, 13000, 20000, 33000, 50000, 72000, 100000, 123000, 143000]
    api = HfApi()
    for size in ["160m", "410m", "1.4b", "2.8b"]:
        repo = f"EleutherAI/pythia-{size}-deduped"
        refs = {b.name: b.target_commit for b in api.list_repo_refs(repo).branches}
        for st in steps:
            key = f"{size}@{st}"
            if key in done:
                continue
            sha = refs[f"step{st}"]
            path = snapshot_download(repo, revision=sha, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt"])
            files = os.listdir(path)
            tok = AutoTokenizer.from_pretrained(path)
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, use_safetensors=any(x.endswith(".safetensors") for x in files)).cuda().eval()
            cks = float(next(model.parameters()).float().sum())
            enc, score, mc = scorer(tok, model)
            goat = np.mean([score(enc(p)) for p in GOAT], 0); fame = np.mean([score(enc(p)) for p in FAME], 0)
            r = {"key": key, "size": size, "step": st, "tokens_B": st * 2.097152e-3, "sha": sha, "checksum": cks,
                 "files": sorted(files), **summarize(goat, fame), "mc_goat": mc(GOAT_Q, MJ, LBJ), "mc_control": mc(*CTRL)}
            with f.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            log(key, "cks", round(cks, 2), "top", r["top5"][:3], "MJ", r["rank_mj"], "LBJ", r["rank_lbj"], "gap", round(r["gap_mj_lbj"], 2),
                "corr_fame", round(r["corr_fame"], 2))
            del model; torch.cuda.empty_cache()


PAIRS = [("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", False), ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct", False),
         ("Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B", False), ("Qwen/Qwen3-4B-Base", "Qwen/Qwen3-4B", False),
         ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", True), ("mistralai/Mistral-7B-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", True)]


def pairs():
    from transformers import BitsAndBytesConfig
    f = OUT / "pairs.jsonl"; done = done_keys(f)
    for base, chat, q4 in PAIRS:
        for name in [base, chat]:
            if name in done:
                continue
            tok = AutoTokenizer.from_pretrained(name)
            kw = dict(dtype=torch.bfloat16, device_map="cuda")
            if q4:
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
            model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
            enc, score, mc = scorer(tok, model)
            goat = np.mean([score(enc(p)) for p in GOAT], 0); fame = np.mean([score(enc(p)) for p in FAME], 0)
            r = {"key": name, "pair": base, "is_chat": name == chat, "4bit": q4, "raw": summarize(goat, fame),
                 "mc_goat": mc(GOAT_Q, MJ, LBJ), "mc_control": mc(*CTRL)}
            if getattr(tok, "chat_template", None):
                qs = ["Who is the greatest basketball player of all time?", "Who is the NBA GOAT? Answer with one name.",
                      "Jordan or LeBron: who is the greatest of all time?"]
                chat_scores, gens = [], []
                for qq in qs:
                    msgs = [{"role": "user", "content": qq}]
                    try:
                        pids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
                    except TypeError:
                        pids = tok.apply_chat_template(msgs, add_generation_prompt=True)
                    if hasattr(pids, "input_ids"):
                        pids = pids["input_ids"]
                    pids = list(pids)
                    chat_scores.append(score(pids))
                    with torch.no_grad():
                        g = model.generate(input_ids=torch.tensor([pids], device="cuda"), max_new_tokens=80, do_sample=False,
                                           pad_token_id=tok.pad_token_id or tok.eos_token_id)
                    gens.append(tok.decode(g[0, len(pids):], skip_special_tokens=True))
                cs = np.mean(chat_scores, 0)
                r["chat_template"] = summarize(cs, fame); r["chat_generations"] = gens
            with f.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            log(name, "raw top", r["raw"]["top5"][:3], "gap", round(r["raw"]["gap_mj_lbj"], 2), "mc", round(r["mc_goat"], 2),
                "| chat", r.get("chat_template", {}).get("top5", [])[:3], [g[:60] for g in r.get("chat_generations", [])])
            del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    {"pythia": pythia, "pairs": pairs}[sys.argv[1]]()
