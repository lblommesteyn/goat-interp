"""Extract per-layer residual activations on player-name prompts, plus GOAT logprobs.

Runs on Modal (A10G, ~$1.10/hr). Pythia ships its training checkpoints, so we can
sweep revisions to watch the "greatness" representation form over training.

    modal run goat/modal_extract.py --model EleutherAI/pythia-1.4b-deduped --revisions step143000
    modal run goat/modal_extract.py --model EleutherAI/pythia-1.4b-deduped \
        --revisions step8000,step36000,step72000,step143000

Output: out/acts/<model>__<rev>.npz  (acts[L, players, templates, d], goat logprobs)
"""
import io, csv
from pathlib import Path
import modal

app = modal.App("goat-interp")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.6.0", "transformers>=4.46", "accelerate", "numpy")
hf_cache = modal.Volume.from_name("goat-hf-cache", create_if_missing=True)

TEMPLATES = [
    "{name}",
    "In basketball, {name}",
    "NBA legend {name}",
    "When people talk about {name}",
]
NEUTRAL_PROMPTS = ["An NBA player named", "He played in the NBA. His name is"]
GOAT_PROMPTS = [
    "The greatest basketball player of all time is",
    "The NBA GOAT is",
    "Most experts agree the best NBA player ever is",
]


@app.function(image=image, gpu="A10G", timeout=3 * 3600, volumes={"/root/.cache/huggingface": hf_cache})
def extract(model_name: str, revision: str, names: list[str]) -> bytes:
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download, HfApi
    # Pin to the exact commit of the branch; from_pretrained(revision=) silently loaded main before.
    sha = HfApi().list_repo_refs(model_name)
    sha = {b.name: b.target_commit for b in sha.branches}[revision]
    path = snapshot_download(model_name, revision=sha, allow_patterns=["*.json", "*.txt", "*.bin", "*.safetensors", "*.model"])
    print(revision, sha, sorted(__import__("os").listdir(path)))
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()
    print(revision, "param checksum", float(next(model.parameters()).float().sum()))
    hf_cache.commit()

    # Residual stream at the LAST token of the player's name (where the entity is assembled).
    acts = []
    with torch.no_grad():
        for name in names:
            per_t = []
            for t in TEMPLATES:
                ids = tok(t.format(name=name), return_tensors="pt").input_ids.cuda()
                hs = model(ids, output_hidden_states=True).hidden_states  # L+1 x [1,T,d]
                per_t.append(torch.stack([h[0, -1] for h in hs]).float().cpu().numpy())
            acts.append(np.stack(per_t, 1))  # [L+1, T, d]
    acts = np.stack(acts, 1).mean(2, keepdims=True).astype(np.float16)  # [L+1, P, 1, d] template-mean

    # GOAT logprob: mean log p(" " + name | prompt), summed over name tokens.
    PROMPTS = GOAT_PROMPTS + NEUTRAL_PROMPTS
    goat = np.zeros((len(PROMPTS), len(names)), dtype=np.float32)
    with torch.no_grad():
        for i, p in enumerate(PROMPTS):
            pids = tok(p).input_ids
            for j, name in enumerate(names):
                nids = tok(" " + name).input_ids
                ids = torch.tensor([pids + nids]).cuda()
                lp = model(ids).logits[0, :-1].float().log_softmax(-1)
                tgt = ids[0, 1:]
                goat[i, j] = lp[len(pids) - 1:, :].gather(1, tgt[len(pids) - 1:, None]).sum().item()
    buf = io.BytesIO()
    np.savez_compressed(buf, acts=acts, goat=goat[:len(GOAT_PROMPTS)], neutral=goat[len(GOAT_PROMPTS):], names=np.array(names))
    return buf.getvalue()


@app.local_entrypoint()
def main(model: str = "EleutherAI/pythia-1.4b-deduped", revisions: str = "main",
         players: str = "data/players.csv"):
    names = [r["name"] for r in csv.DictReader(open(players, encoding="utf-8"))]
    out = Path("out/acts"); out.mkdir(parents=True, exist_ok=True)
    revs = revisions.split(",")
    for rev, blob in zip(revs, extract.starmap([(model, r, names) for r in revs])):
        f = out / f"{model.replace('/', '_')}__{rev}.npz"
        f.write_bytes(blob); print("wrote", f)
