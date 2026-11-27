"""One row per model from out/pipeline/*.npz -> out/sweep_summary.csv (+ printed table).

    .venv/Scripts/python goat/summarize_sweep.py
"""
import re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("data/players.csv"); df = df.fillna(df.median(numeric_only=True))
MJ, LBJ = df.index[df.name == "Michael Jordan"][0], df.index[df.name == "LeBron James"][0]
SIZE_OVERRIDE = {"Mistral-Nemo-Base-2407": 12, "GLM-4.7-Flash": 30, "Mixtral-8x7B-v0.1": 47}
POST_TRAINED = {"Qwen3.5-27B", "Qwen3.6-27B", "Qwen3.8-27B", "GLM-4-9B-0414", "GLM-4.7-Flash", "Muse-Glimmer-30B"}


def family(name):
    for pat, fam in [(r"^Qwen1\.5", "Qwen1.5"), (r"^Qwen2\.5", "Qwen2.5"), (r"^Qwen2-", "Qwen2"), (r"^Qwen3\.5", "Qwen3.5"),
                     (r"^Qwen3\.[68]", "Qwen3.6+"), (r"^Qwen3-", "Qwen3"), (r"^(Mistral|Ministral|Mixtral)", "Mistral"),
                     (r"^(glm|GLM)", "GLM"), (r"^Muse", "Muse"), (r"^pythia", "Pythia")]:
        if re.search(pat, name, re.I):
            return fam
    return "other"


def size_b(name):
    if name in SIZE_OVERRIDE:
        return SIZE_OVERRIDE[name]
    m = re.findall(r"(\d+(?:\.\d+)?)B", name, re.I)
    return float(m[-1]) if "A3B" not in name and "A2.7B" not in name else float(m[0])


def rank(scores, k):
    return int((scores > scores[k]).sum() + 1)


rows = []
for f in sorted(Path("out/pipeline").glob("*.npz")):
    z = np.load(f, allow_pickle=True)
    name = f.stem.split("_", 1)[1]
    g, n = z["goat"].mean(0), z["neutral"].mean(0)
    d = pd.DataFrame({"g": g, "n": n, "p": df.production, "a": df.accolades})
    r2 = lambda cols: LinearRegression().fit(d[cols], d.g).score(d[cols], d.g)
    pt = list(z["probe_targets"])
    row = {"model": name, "family": family(name), "size_b": size_b(name), "post_trained": name in POST_TRAINED,
           "goat1": df.name[int(np.argmax(g))], "mj_rank": rank(g, MJ), "lbj_rank": rank(g, LBJ),
           "fame_r2": r2(["n"]), "plus_stats_acc": r2(["n", "p", "a"]) - r2(["n"])}
    for t in ["first_season", "production", "accolades", "rings", "shuffled"]:
        row[f"probe_{t}"] = float(z["probe"][:, pt.index(t)].max())
    base = z["abl_none"].mean(0)
    for c in ["random", "fame", "accolades_m", "production_m", "rings_m"]:
        s = z[f"abl_{c}"].mean(0)
        row[f"{c}_top1"] = df.name[int(np.argmax(s))]
        row[f"{c}_r"] = float(np.corrcoef(s, base)[0, 1])
    rows.append(row)
S = pd.DataFrame(rows).sort_values(["family", "size_b"])
S.to_csv("out/sweep_summary.csv", index=False)
short = lambda x: {"Michael Jordan": "MJ", "LeBron James": "LBJ"}.get(x, x)
show = S[["model", "size_b", "goat1", "mj_rank", "lbj_rank", "fame_r2", "plus_stats_acc", "probe_production",
          "random_top1", "production_m_top1", "accolades_m_top1", "fame_top1"]].copy()
for c in ["goat1", "random_top1", "production_m_top1", "accolades_m_top1", "fame_top1"]:
    show[c] = show[c].map(short)
print(show.round(3).to_string(index=False))
print(f"\n{len(S)} models. #1 = MJ in {(S.goat1 == 'Michael Jordan').sum()}, LBJ in {(S.goat1 == 'LeBron James').sum()}")
mjtop = S[S.goat1 == "Michael Jordan"]
for c in ["production_m", "accolades_m", "rings_m", "fame", "random"]:
    print(f"  among MJ-#1 models, ablate {c:<13} -> LeBron #1 in {(mjtop[c + '_top1'] == 'LeBron James').sum()}/{len(mjtop)}")
