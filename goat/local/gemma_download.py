"""Download Gemma-2-2B (ungated unsloth mirror, copied in under the official name), Gemma Scope
residual SAEs for every layer, and the circuit-tracer transcoders. Run once, online.

    set HF_HOME=D:\\goat-interp\\hf
    D:\\goat-interp\\venv\\Scripts\\python goat/local/gemma_download.py
"""
import json, os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download, list_repo_files

hub = Path(os.environ["HF_HOME"]) / "hub"
src = Path(snapshot_download("unsloth/gemma-2-2b", allow_patterns=["*.json", "*.safetensors", "tokenizer*"]))
snap = hub / "models--google--gemma-2-2b" / "snapshots" / "mirror"
snap.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if not (snap / f.name).exists():
        shutil.copy2(f.resolve(), snap / f.name)
(hub / "models--google--gemma-2-2b" / "refs").mkdir(exist_ok=True)
(hub / "models--google--gemma-2-2b" / "refs" / "main").write_text("mirror")

files = list_repo_files("google/gemma-scope-2b-pt-res")
sae = {}
for L in range(26):
    cand = [f for f in files if f.startswith(f"layer_{L}/width_16k/") and f.endswith("params.npz")]
    best = min(cand, key=lambda f: abs(int(f.split("average_l0_")[1].split("/")[0]) - 80))
    sae[L] = hf_hub_download("google/gemma-scope-2b-pt-res", best)
    print(L, best)
Path("D:/goat-interp/sae_paths.json").write_text(json.dumps(sae))

import torch
from circuit_tracer.utils.hf_utils import load_transcoder_from_hub
load_transcoder_from_hub("gemma", device=torch.device("cpu"), dtype=torch.bfloat16)
print("done")
