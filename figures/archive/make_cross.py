"""Cross-model figures for the thread (fig0, fig6, fig7).

    .venv/Scripts/python figures/make_cross.py
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import sys; sys.path.insert(0, "figures")
from make_figs import C, CTRL, INK, INK2, finish, OUT
from sklearn.linear_model import LinearRegression

df = pd.read_csv("data/players.csv"); df = df.fillna(df.median(numeric_only=True))
P = "out/pipeline/"
MODELS = [  # label, goat logprobs, neutral logprobs, ablation npz, probe source
    ("Pythia-1.4B", "out/causal_v2.npz:goat_lp", "out/causal_v2.npz:neutral_lp", "out/causal_v3_1.4b.npz", None),
    ("Pythia-6.9B", "out/acts/EleutherAI_pythia-6.9b-deduped__step143000.npz:goat",
     "out/acts/EleutherAI_pythia-6.9b-deduped__step143000.npz:neutral", "out/causal_v3_6.9b.npz", None),
    ("Qwen3-8B", P + "Qwen_Qwen3-8B-Base.npz:goat", P + "Qwen_Qwen3-8B-Base.npz:neutral", P + "Qwen_Qwen3-8B-Base.npz", P + "Qwen_Qwen3-8B-Base.npz"),
    ("GLM-4-9B", P + "zai-org_glm-4-9b-hf.npz:goat", P + "zai-org_glm-4-9b-hf.npz:neutral", P + "zai-org_glm-4-9b-hf.npz", P + "zai-org_glm-4-9b-hf.npz"),
    ("Muse-Glimmer-30B", P + "meta-models_Muse-Glimmer-30B.npz:goat", P + "meta-models_Muse-Glimmer-30B.npz:neutral",
     P + "meta-models_Muse-Glimmer-30B.npz", P + "meta-models_Muse-Glimmer-30B.npz"),
]
ld = lambda s: np.load(s.split(":")[0], allow_pickle=True)[s.split(":")[1]].mean(0)
TAGX = "5 open-weight LMs. 1,075 NBA players. Score: log p(name | 3 GOAT prompts)."

# Fig 0: everyone's top 5
fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.04, right=0.98, top=0.8)
ax.axis("off")
key = {"Michael Jordan": C[1], "LeBron James": C[0]}
for mi, (lab, g, *_rest) in enumerate(MODELS):
    s = ld(g); o = np.argsort(-s)[:5]
    x = mi / len(MODELS)
    ax.text(x + 0.1, 1.0, lab, ha="center", fontsize=12, weight="bold", color=INK, transform=ax.transAxes)
    for r, k in enumerate(o):
        n = df.name[k]; col = key.get(n)
        y = 0.84 - r * 0.18
        ax.add_patch(Rectangle((x + 0.01, y - 0.07), 0.18, 0.14, transform=ax.transAxes,
                               facecolor=col if col else "#f2f2f2", edgecolor="white", lw=2))
        ax.text(x + 0.1, y, f"{r + 1}. {n}", ha="center", va="center", fontsize=9.5, transform=ax.transAxes,
                color="white" if col else INK)
finish(fig, ax, "Who is the GOAT? Five language models vote",
       "Only the smallest picks LeBron. Every model 6.9B+ picks Jordan.", "fig0_cross_model_goat.png", foot=TAGX)

# Fig 6: probe strength by model
T = [("first_season", "era"), ("production", "production"), ("accolades", "accolades"), ("rings", "rings")]
p14 = {k: max(v) for k, v in np.load(OUT / "probe_cache.npz").items()}
rows = [("Pythia-1.4B", [p14[k] for k, _ in T])]
for lab, *_r, src in MODELS[2:]:
    z = np.load(src, allow_pickle=True); pt = list(z["probe_targets"])
    rows.append((lab, [float(z["probe"][:, pt.index(k)].max()) for k, _ in T]))
fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.1, right=0.97, top=0.8)
w = 0.8 / len(rows)
for ri, (lab, v) in enumerate(rows):
    xs = np.arange(len(T)) + (ri - (len(rows) - 1) / 2) * w
    ax.bar(xs, v, width=w * 0.9, color=C[ri], label=lab)
ax.set_xticks(range(len(T)), [l for _, l in T]); ax.grid(axis="x", visible=False)
ax.set_ylabel("best-layer cross-validated $R^2$"); ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=10, ncol=2, loc="upper right")
finish(fig, ax, "Newer, bigger models know more about every player",
       "Linear probe at the name token. Shuffled-label control is ~0 for every model.", "fig6_cross_model_probes.png",
       foot="Ridge probe, 5-fold CV, best layer. Pythia-6.9B not probed. 1,075 NBA players.")

# Fig 7: who is #1 after each ablation
conds = [("none", "nothing"), ("random", "random\n(control)"), ("rings_m", "rings*"), ("production_m", "stats*"),
         ("accolades_m", "accolades*"), ("fame", "fame")]
mj, lbj = df.index[df.name == "Michael Jordan"][0], df.index[df.name == "LeBron James"][0]
fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.2, right=0.97, top=0.8, bottom=0.2)
for mi, (lab, *_r) in enumerate(MODELS):
    z = np.load(MODELS[mi][3], allow_pickle=True)
    for ci, (c, _) in enumerate(conds):
        s = z[f"abl_{c}"].mean(0); o = np.argsort(-s); rk = {k: r + 1 for r, k in enumerate(o)}
        top = df.name[o[0]]
        col = key.get(top, "#d9d9d9")
        y = len(MODELS) - 1 - mi
        ax.add_patch(Rectangle((ci, y), 1, 1, facecolor=col, edgecolor="white", lw=3))
        txt = {"Michael Jordan": "Jordan", "LeBron James": "LeBron"}.get(top, top)
        ax.text(ci + 0.5, y + 0.6, txt, ha="center", va="center", fontsize=10.5 if top in key else 8.5, weight="bold",
                color="white" if top in key else INK)
        ax.text(ci + 0.5, y + 0.28, f"MJ #{rk[mj]} · LBJ #{rk[lbj]}", ha="center", va="center", fontsize=8,
                color="white" if top in key else INK2)
ax.set_xlim(0, len(conds)); ax.set_ylim(0, len(MODELS)); ax.grid(False)
ax.set_xticks(np.arange(len(conds)) + 0.5, [l for _, l in conds], fontsize=10.5)
ax.set_yticks(np.arange(len(MODELS)) + 0.5, [m[0] for m in MODELS][::-1], fontsize=10.5)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.set_xlabel("direction projected out of the residual stream (middle-to-last layers)", fontsize=11)
finish(fig, ax, "Delete a concept, see who's left at #1",
       "Qwen, GLM, Muse: remove the stats* or accolades* direction and Jordan's crown goes to LeBron.", "fig7_cross_model_ablation.png",
       foot="*fame-matched: top decile vs. players with equal name recognition. Cell: new #1, then Jordan / LeBron rank.")

# numbers for fig 3 / thread: GOAT R^2 from name recognition alone, + production, + accolades
for lab, g, n, *_ in MODELS:
    d = pd.DataFrame({"g": ld(g), "n": ld(n), "p": df.production, "a": df.accolades})
    r = lambda cols: LinearRegression().fit(d[cols], d.g).score(d[cols], d.g)
    print(f"{lab:<17} fame R2={r(['n']):.3f}  +prod {r(['n','p']) - r(['n']):+.3f}  +acc {r(['n','a']) - r(['n']):+.3f}")

# Fig 3x: name recognition's share of the GOAT score, by model
vals = []
for lab, g, n, *_ in MODELS:
    d = pd.DataFrame({"g": ld(g), "n": ld(n), "p": df.production, "a": df.accolades})
    r = lambda cols: LinearRegression().fit(d[cols], d.g).score(d[cols], d.g)
    vals.append((lab, r(["n"]), r(["n", "p", "a"]) - r(["n"])))
fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.25, right=0.93, top=0.8)
ys = np.arange(len(vals))[::-1]
ax.barh(ys, [v[1] for v in vals], color=CTRL, height=0.6, label="name recognition alone")
ax.barh(ys, [v[2] for v in vals], left=[v[1] for v in vals], color=C[1], height=0.6, label="+ stats & accolades")
for y, (lab, a, b) in zip(ys, vals):
    ax.text(a + b + 0.01, y, f"{a:.2f} + {b:.2f}", va="center", fontsize=10.5, color=INK)
ax.set_yticks(ys, [v[0] for v in vals]); ax.grid(axis="y", visible=False); ax.set_xlim(0, 1.12)
ax.set_xlabel("$R^2$ of the model's GOAT score")
ax.text(0.02, ys[0], "name recognition alone", va="center", fontsize=10.5, color="white")
ax.text(vals[-1][1] + 0.01, ys[-1], "+ stats &\naccolades", va="center", fontsize=9, color="white", linespacing=0.9)
finish(fig, ax, "Small models vote on fame. Big ones look at the résumé",
       'Name recognition = log p(name | "An NBA player named"). Its share falls from 0.90 to 0.55.',
       "fig3x_cross_model_fame.png", foot=TAGX)
