"""Figures from the 41-model sweep + 9-model deep analysis.

    .venv/Scripts/python figures/make_sweep.py   (run goat/summarize_sweep.py first)
"""
import json, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from make_figs import C, CTRL, INK, INK2, finish

S = pd.read_csv("out/sweep_summary.csv")
FAM = ["Qwen1.5", "Qwen2", "Qwen2.5", "Qwen3", "Qwen3.5", "Qwen3.6+", "Mistral", "GLM", "Muse"]
# 8 validated categorical slots max: fold Qwen3.6+ into Qwen3.5's color with a hollow marker, Muse gets slot 8 (red)
COL = {"Qwen1.5": C[0], "Qwen2": C[1], "Qwen2.5": C[2], "Qwen3": C[3], "Qwen3.5": C[4], "Qwen3.6+": C[4],
       "Mistral": "#008a17", "GLM": "#6a4ce2", "Muse": "#ec4647"}
TAG = f"{len(S)} open-weight LMs from Qwen (1.5 to 3.8), Mistral, GLM, Muse. 1,075 NBA players."


def family_scatter(ycol, ylabel, title, sub, fname, ylim=None):
    fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.1, right=0.8, top=0.8)
    for fam in FAM:
        d = S[S.family == fam].sort_values("size_b")
        if d.empty:
            continue
        hollow = fam == "Qwen3.6+"
        ax.plot(d.size_b, d[ycol], color=COL[fam], lw=1.5, alpha=0.6, zorder=2)
        ax.scatter(d.size_b, d[ycol], s=60, color="white" if hollow else COL[fam], edgecolor=COL[fam],
                   linewidth=2 if hollow else 1.5, zorder=3, label=fam)
    ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32], ["0.5B", "1B", "2B", "4B", "8B", "16B", "32B"])
    ax.set_xlabel("parameters (total, log scale)"); ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=10.5)
    finish(fig, ax, title, sub, fname, foot=TAG)


family_scatter("fame_r2", "name recognition $R^2$ of GOAT score",
               "Bigger models lean less on name recognition", "Every Qwen generation follows the same curve. Mistral-7B is the outlier: it leans on stats most.",
               "fig8_sweep_fame.png", (0.4, 1.0))
family_scatter("probe_production", "best-layer probe $R^2$ (career production)",
               "Bigger models encode players' stats better", "Linear probe at the name token. Every family climbs with scale.",
               "fig9_sweep_probe.png", (0.2, 0.9))

# Fig 10: ablation flip rate
mj = S[S.goat1 == "Michael Jordan"]
conds = [("random", "random (control)"), ("rings_m", "rings*"), ("fame", "fame"), ("production_m", "stats*"),
         ("accolades_m", "accolades*")]
rates = [(mj[c + "_top1"] == "LeBron James").mean() for c, _ in conds]
fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.25, right=0.93, top=0.8)
ys = np.arange(len(conds))
ax.barh(ys, rates, color=[CTRL] + [C[0]] * (len(conds) - 1), height=0.6)
for y, r in zip(ys, rates):
    ax.text(r + 0.01, y, f"{r:.0%}  ({int(round(r * len(mj)))}/{len(mj)})", va="center", fontsize=11, color=INK)
ax.set_yticks(ys, [l for _, l in conds]); ax.grid(axis="y", visible=False); ax.set_xlim(0, 1)
ax.set_xlabel("share of Jordan-#1 models where LeBron becomes #1 after ablation")
finish(fig, ax, "Delete 'accolades' and LeBron becomes the GOAT",
       f"Across {len(mj)} models that pick Jordan. A random direction almost never flips it.", "fig10_sweep_flip.png",
       foot="*fame-matched: top decile vs. players with equal name recognition. Projected out of middle-to-last layers.")

# Fig 11: head-to-head criteria heatmap (deep models that pass the MC control)
rows = []
for f in sorted(glob.glob("out/deep/*.json")):
    d = json.load(open(f, encoding="utf-8"))
    if d["mc_control"] < 1:
        continue
    rows.append((d["model"].split("/")[-1].replace("-Base", "").replace("-hf", ""), d["mc_criteria"], d["mc_goat"]))
crit = ["peak", "rings", "finals", "clutch", "dominance", "cultural", "fame", "scoring", "defense", "mvp", "all_around", "longevity"]
lab = {"all_around": "all-around stats", "mvp": "MVP seasons", "cultural": "cultural impact"}
M = np.array([[r[1][c] for c in crit] for r in rows])
fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.2, right=0.97, top=0.8, bottom=0.27)
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f8b48d", "#c2410c"])
lim = np.abs(M).max()
ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=8.5, color=INK)
ax.set_xticks(range(len(crit)), [lab.get(c, c) for c in crit], rotation=35, ha="right", fontsize=10.5)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10.5); ax.grid(False)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
finish(fig, ax, "Jordan or LeBron? Asked criterion by criterion",
       "Orange = Jordan, blue = LeBron. All give Jordan peak, rings and fame. Several give LeBron longevity.",
       "fig11_criteria.png", foot="Forced choice '(A)/(B)', both orders averaged (logit units). Models that fail a known-answer control are excluded.")

# Fig 12: head knockout
rows = []
for f in sorted(glob.glob("out/deep/*.json")):
    d = json.load(open(f, encoding="utf-8"))
    s = sum(d["B_attn_dla_by_layer"]) + sum(d["B_mlp_dla"])
    if d["mc_control"] < 1 or abs(s - d["mc_goat"]) > 0.25 * abs(d["mc_goat"]):
        continue  # only models whose attribution decomposition adds up
    k = d["B_knockout"]["20"]
    rows.append((d["model"].split("/")[-1].replace("-Base", "").replace("-hf", ""), d["mc_goat"], k["top"], k["random_mean"]))
fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.1, right=0.97, top=0.8, bottom=0.2)
x = np.arange(len(rows)); w = 0.27
for off, idx, col, l in [(-w, 1, INK2, "intact"), (0, 3, CTRL, "20 random heads removed"), (w, 2, C[1], "top-20 Jordan heads removed")]:
    ax.bar(x + off, [r[idx] for r in rows], width=w * 0.92, color=col, label=l)
ax.set_xticks(x, [r[0] for r in rows], fontsize=10.5); ax.grid(axis="x", visible=False)
ax.set_ylabel("Jordan preference (logit, A/B averaged)"); ax.axhline(0, color=INK2, lw=0.8)
ax.set_ylim(0, 7.5); ax.legend(frameon=False, fontsize=10.5, loc="upper left", ncol=3)
finish(fig, ax, "A few attention heads carry the Jordan pick",
       "Top 20 heads (of ~1,000) carry 60-75% in Qwen1.5, Qwen3 and GLM. Mistral's pick is spread out.",
       "fig12_knockout.png", foot="Heads ranked by direct logit attribution on 'Who is the GOAT? (A)/(B)'. Only models whose attribution sums to the measured logit.")
