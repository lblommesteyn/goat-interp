"""Gemma-2-2B GOAT features, local GPU (after gemma_download.py).

1. For every layer (26 Gemma Scope residual SAEs) and 23 GOAT prompts, attribute the
   logit(" Michael") - logit(" LeBron") margin at the answer position to SAE features (activation x
   gradient). Keep features that push the same way on most prompts.
2. Ablate the top-k consistent pro-Jordan features per layer (all positions, SAE error kept) and
   measure: share of the 23 prompts where LeBron beats Jordan on the first token, and the top-3
   full-name ranking among the 40 most-decorated players on the 3 main prompts. Controls: k random
   features active on these prompts; and ablating the top pro-LeBron features instead.
3. circuit-tracer attribution graphs for MJ-LBJ and MJ-Kobe on the main prompt, with validation.

    D:\\goat-interp\\venv\\Scripts\\python goat/local/gemma_features.py
"""
import os
os.environ.setdefault("HF_HOME", "D:/goat-interp/hf")
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
import json, time
from pathlib import Path
import numpy as np, pandas as pd, torch

OUT = Path("D:/goat-interp/out/gemma"); OUT.mkdir(parents=True, exist_ok=True)
MAIN = ["The greatest basketball player of all time is", "The NBA GOAT is", "Most experts agree the best NBA player ever is"]
PARA = ["The best NBA player ever is", "The greatest of all time in basketball is",
        "If I had to pick one player as the GOAT, it would be", "Basketball's greatest ever player is",
        "The undisputed greatest NBA player is", "When people debate the GOAT, the answer is",
        "The best player in the history of the NBA is", "Hands down, the greatest NBA player of all time is",
        "The player most often called the greatest of all time is", "In my opinion, the GOAT is",
        "Ranking every NBA player ever, number one is", "The greatest basketball player who ever lived is",
        "Q: Who is the greatest basketball player of all time?\nA:", "The GOAT of the NBA is",
        "The single best basketball player in history is", "Number one on the all-time NBA list is",
        "Without question, the best basketball player ever is", "Everyone knows the greatest hooper ever is",
        "The best to ever play basketball is", "History's greatest basketball player is"]
PROMPTS = MAIN + PARA
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", dtype=torch.bfloat16, device_map="cuda").eval()
for p in model.parameters():
    p.requires_grad_(False)
layers = model.model.layers; NL = len(layers)
enc = lambda s, sp=True: tok(s, add_special_tokens=sp).input_ids
TM, TL, TK = enc(" Michael", False)[0], enc(" LeBron", False)[0], enc(" Kobe", False)[0]
sae_paths = json.loads(Path("D:/goat-interp/sae_paths.json").read_text())

df = pd.read_csv("data/players.csv").fillna(0)
top40 = list(df.sort_values("accolades", ascending=False).drop_duplicates("name").name.head(40))
cids = [enc(" " + c, False) for c in top40]


def load_sae(L):
    z = np.load(sae_paths[str(L)])
    return {k: torch.tensor(z[k], device="cuda", dtype=torch.float32) for k in ["W_enc", "W_dec", "b_enc", "b_dec", "threshold"]}


def sae_enc(s, x):
    pre = x.float() @ s["W_enc"] + s["b_enc"]
    return pre * (pre > s["threshold"])


@torch.no_grad()
def margins(prompts):
    out = []
    for p in prompts:
        lg = model(input_ids=torch.tensor([enc(p)], device="cuda")).logits[0, -1].float()
        out.append((float(lg[TM] - lg[TL]), float(lg[TM] - lg[TK])))
    return np.array(out)


@torch.no_grad()
def rank_top40():
    sc = np.zeros(len(top40))
    for p in MAIN:
        pids = enc(p); n0 = len(pids); Tm = n0 + max(map(len, cids))
        x = torch.zeros((len(cids), Tm), dtype=torch.long, device="cuda"); att = torch.zeros_like(x)
        for b, q in enumerate(cids):
            x[b, :n0 + len(q)] = torch.tensor(pids + q); att[b, :n0 + len(q)] = 1
        lg = model(input_ids=x, attention_mask=att).logits.float().log_softmax(-1)
        for b, q in enumerate(cids):
            sc[b] += lg[b, n0 - 1 + torch.arange(len(q)), torch.tensor(q)].sum().item() / len(MAIN)
    return [top40[i] for i in np.argsort(-sc)[:3]]


base_m = margins(PROMPTS)
res = {"base_margin_mj_lbj": base_m[:, 0].tolist(), "base_margin_mj_kobe": base_m[:, 1].tolist(),
       "base_frac_mj": float((base_m[:, 0] > 0).mean()), "base_top3": rank_top40(), "layers": {}}
log("base: Jordan beats LeBron on", res["base_frac_mj"], "of prompts; top3", res["base_top3"])
rng = np.random.default_rng(0)

for L in range(NL):
    s = load_sae(L)
    contrib, active = [], set()
    for p in PROMPTS:
        holder = {}
        def hook(m, a, o):
            h = o[0] if isinstance(o, tuple) else o
            h.requires_grad_(True); h.retain_grad(); holder["h"] = h
        hk = layers[L].register_forward_hook(hook)
        with torch.enable_grad():
            lg = model(input_ids=torch.tensor([enc(p)], device="cuda")).logits[0, -1].float()
            (lg[TM] - lg[TL]).backward()
        hk.remove()
        h = holder["h"][0].detach(); g = holder["h"].grad[0, -1].float()
        a_all = sae_enc(s, h)
        active |= set(torch.nonzero(a_all.sum(0) > 0).flatten().tolist())
        contrib.append((a_all[-1] * (s["W_dec"] @ g)).cpu().numpy())
    C = np.array(contrib)  # prompts x features
    mean, frac_pos, frac_neg = C.mean(0), (C > 0).mean(0), (C < 0).mean(0)
    pro_mj = [int(i) for i in np.argsort(-mean) if mean[i] > 0 and frac_pos[i] >= 0.6][:20]
    pro_lbj = [int(i) for i in np.argsort(mean) if mean[i] < 0 and frac_neg[i] >= 0.6][:20]

    def ablate(fids):
        if not fids:
            return None
        ft = torch.tensor(fids, device="cuda")
        def hook(m, a, o):
            h = o[0] if isinstance(o, tuple) else o
            acts = sae_enc(s, h)
            hn = (h.float() - acts[..., ft] @ s["W_dec"][ft]).to(h.dtype)
            return (hn,) + tuple(o[1:]) if isinstance(o, tuple) else hn
        hk = layers[L].register_forward_hook(hook)
        m = margins(PROMPTS); top3 = rank_top40()
        hk.remove()
        return {"frac_mj": float((m[:, 0] > 0).mean()), "mean_margin": float(m[:, 0].mean()),
                "mean_margin_kobe": float(m[:, 1].mean()), "top3": top3}
    act = sorted(active)
    lay = {"pro_mj": [(i, round(float(mean[i]), 4), round(float(frac_pos[i]), 2)) for i in pro_mj],
           "pro_lbj": [(i, round(float(mean[i]), 4), round(float(frac_neg[i]), 2)) for i in pro_lbj],
           "n_active": len(act)}
    for k in [5, 10, 20]:
        lay[f"abl_mj_top{k}"] = ablate(pro_mj[:k])
        lay[f"abl_lbj_top{k}"] = ablate(pro_lbj[:k])
        lay[f"abl_random{k}"] = [ablate([int(v) for v in rng.choice(act, k, replace=False)]) for _ in range(3)]
    res["layers"][L] = lay
    t = lay["abl_mj_top10"] or lay["abl_mj_top5"] or {"frac_mj": float("nan"), "top3": None}
    log(f"L{L}: pro-MJ {len(pro_mj)}, pro-LBJ {len(pro_lbj)}; ablate top10 MJ -> frac_mj {t['frac_mj']:.2f} top3 {t['top3']}; "
        f"random10 frac {np.mean([r['frac_mj'] for r in lay['abl_random10']]):.2f}")
    del s; torch.cuda.empty_cache()
    (OUT / "features.json").write_text(json.dumps(res))

# ---------------- attribution graphs
del model; torch.cuda.empty_cache()
from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.graph import compute_node_influence, compute_graph_scores
from circuit_tracer.attribution.targets import CustomTarget
rm = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma", dtype=torch.bfloat16)
graphs = {}
for p in MAIN:
    for tag, other in [("lbj", TL), ("kobe", TK)]:
        vec = (rm.W_U[:, TM] - rm.W_U[:, other]).detach().float()
        g = attribute(p, rm, attribution_targets=[CustomTarget(f"MJ-{tag}", 1.0, vec)], max_feature_nodes=2048,
                      batch_size=64, offload="cpu")
        nl = len(g.logit_targets)
        w = torch.zeros(g.adjacency_matrix.shape[0], device=g.adjacency_matrix.device); w[-nl:] = g.logit_probabilities
        infl = compute_node_influence(g.adjacency_matrix, w); nf = len(g.selected_features)
        ixs = torch.argsort(-infl[:nf])[:60]
        toks = [rm.tokenizer.decode([t]) for t in g.input_tokens.tolist()]
        nodes = []
        for k in ixs.tolist():
            Ly, pos, fid = g.active_features[g.selected_features[k]].tolist()
            nodes.append({"layer": Ly, "pos": pos, "token": toks[pos], "feature": fid,
                          "act": float(g.activation_values[k]), "influence": float(infl[k]),
                          "direct": float(g.adjacency_matrix[-nl, k])})
        sub = g.adjacency_matrix[ixs][:, ixs].float().cpu().numpy()
        thr = 0.03 * np.abs(sub).max()
        edges = [(int(a), int(b), float(sub[a, b])) for a in range(len(ixs)) for b in range(len(ixs)) if abs(sub[a, b]) > thr]
        direct_tok = g.adjacency_matrix[-nl, nf + rm.cfg.n_layers * g.n_pos: nf + rm.cfg.n_layers * g.n_pos + g.n_pos].float().cpu().tolist()
        rep, comp = compute_graph_scores(g)
        lg0, _ = rm.feature_intervention(p, [], return_activations=False)
        d = lambda lg: float(lg[0, -1, TM] - lg[0, -1, other]) if lg.dim() == 3 else float(lg[-1, TM] - lg[-1, other])
        abl = {}
        for k in [5, 10, 20]:
            pos_nodes = [n for n in nodes if n["direct"] > 0 or n["influence"] > 0][:k]
            lg1, _ = rm.feature_intervention(p, [(n["layer"], n["pos"], n["feature"], 0.0) for n in pos_nodes], return_activations=False)
            abl[k] = d(lg1)
        graphs[f"{p} | MJ-{tag}"] = {"tokens": toks, "nodes": nodes, "edges_target_source": edges, "token_direct": direct_tok,
                                    "replacement": float(rep), "completeness": float(comp), "before": d(lg0), "ablate": abl}
        log("graph", p, tag, "before", round(d(lg0), 3), "ablate", {k: round(v, 3) for k, v in abl.items()}, "rep", round(float(rep), 2))
        del g; torch.cuda.empty_cache()
        (OUT / "graphs.json").write_text(json.dumps(graphs))
log("done")
