"""All thread figures, one script, phone-readable. Run from repo root:
    .venv/Scripts/python figures/make_final.py
Inputs: out/sweep_summary.csv (goat/summarize_sweep.py), out/pipeline/*.npz, out/deep/*.json,
out/pile_counts.json, out/causal_v2.npz (Pythia steering).
"""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

OUT = Path("figures")
INK, INK2, GRID = "#191919", "#555555", "#e6e6e6"
MJ_C, LBJ_C, KOBE_C, OTHER_C, BAR, CTRL = "#f47230", "#257de0", "#f2a600", "#d9d9d9", "#257de0", "#9c9c9c"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 15,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.labelsize": 15, "xtick.color": INK, "ytick.color": INK,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 200, "figure.facecolor": "white",
})
W, H = 8, 4.5


def fig_(h=H, **adj):
    fig, ax = plt.subplots(figsize=(W, h))
    fig.subplots_adjust(**{"left": 0.12, "right": 0.96, "top": 0.82, "bottom": 0.2, **adj})
    return fig, ax


def save(fig, title, name, note=None, source=None):
    fig.text(0.04, 0.965, title, fontsize=19, weight="bold", color=INK, va="top")
    if note:
        fig.text(0.04, 0.895, note, fontsize=13.5, color=INK2, va="top")
    if source:
        fig.text(0.04, 0.02, source, fontsize=10.5, color=INK2, va="bottom")
    fig.savefig(OUT / name); plt.close(fig); print("wrote", name)


S = pd.read_csv("out/sweep_summary.csv")
players = pd.read_csv("data/players.csv")
SRC = "41 open-weight models (Qwen 1.5-3.8, Mistral, GLM-4, Muse-Glimmer). 1,075 NBA players."
PICK = {"Michael Jordan": MJ_C, "LeBron James": LBJ_C, "Kobe Bryant": KOBE_C}

# t01: how often deleting a concept moves #1 to LeBron
mj = S[S.goat1 == "Michael Jordan"]
conds = [("accolades_m", "Accolades"), ("production_m", "Stats"), ("fame", "Fame"), ("rings_m", "Rings"), ("random", "Random direction")]
vals = [(mj[c + "_top1"] == "LeBron James").sum() for c, _ in conds]
fig, ax = fig_(left=0.28, right=0.9)
ys = np.arange(len(conds))[::-1]
ax.barh(ys, vals, color=[BAR] * 4 + [CTRL], height=0.62)
for y, v in zip(ys, vals):
    ax.text(v + 0.4, y, f"{v} of {len(mj)}", va="center", fontsize=14, color=INK)
ax.set_yticks(ys, [l for _, l in conds]); ax.grid(axis="y", visible=False); ax.set_xlim(0, len(mj))
ax.set_xlabel("Models where LeBron becomes #1")
save(fig, "Removing a concept from the model", "t01_flip.png",
     note=f"{len(mj)} models that rank Jordan #1. Each concept is removed from the middle-to-last layers.",
     source="Accolades, stats and rings directions are matched for name recognition.")

# t03: every model's pick
fams = ["Qwen1.5", "Qwen2", "Qwen2.5", "Qwen3", "Qwen3.5", "Qwen3.6+", "Mistral", "GLM", "Muse"]
fams = [f for f in fams if (S.family == f).any()]
ncol = S.groupby("family").size().max()
fig, ax = fig_(left=0.14, right=0.98, bottom=0.16, top=0.86)
for yi, fam in enumerate(fams[::-1]):
    for xi, (_, r) in enumerate(S[S.family == fam].sort_values("size_b").iterrows()):
        ax.add_patch(Rectangle((xi, yi), 0.93, 0.86, facecolor=PICK.get(r.goat1, OTHER_C), edgecolor="none"))
        ax.text(xi + 0.465, yi + 0.43, f"{r.size_b:g}B", ha="center", va="center", fontsize=12,
                color=INK if r.goat1 == "Kobe Bryant" else "white", weight="bold")
ax.set_xlim(0, ncol); ax.set_ylim(0, len(fams)); ax.set_xticks([])
ax.set_yticks(np.arange(len(fams)) + 0.43, fams[::-1], fontsize=13)
ax.grid(False); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
x0 = 0.14
for n, c in PICK.items():
    fig.patches.append(Rectangle((x0, 0.045), 0.022, 0.04, transform=fig.transFigure, facecolor=c))
    t = fig.text(x0 + 0.03, 0.065, f"{n}  {(S.goat1 == n).sum()}", fontsize=13.5, va="center", color=INK)
    x0 += 0.27
save(fig, "Each model's pick for the NBA GOAT", "t03_vote.png", note="Rows are model families, boxes are model sizes.")


def size_scatter(col, ylabel, title, name, ylim, note):
    fig, ax = fig_(left=0.13)
    ax.scatter(S.size_b, S[col], s=55, color=BAR, alpha=0.75, edgecolor="white", linewidth=1, zorder=3)
    bins = [0, 1, 2.5, 5, 10, 20, 40]
    mids, meds = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        d = S[(S.size_b > lo) & (S.size_b <= hi)]
        if len(d):
            mids.append(np.exp(np.log(d.size_b).mean())); meds.append(d[col].median())
    ax.plot(mids, meds, color=INK, lw=2.5, zorder=4)
    ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32], ["0.5B", "1B", "2B", "4B", "8B", "16B", "32B"])
    ax.minorticks_off(); ax.set_xlim(0.4, 60)
    ax.set_xlabel("Model size (parameters)"); ax.set_ylabel(ylabel); ax.set_ylim(*ylim)
    save(fig, title, name, note=note, source=SRC)


size_scatter("fame_r2", "Share explained (R²)", "How much of the GOAT score is name recognition", "t04_fame.png", (0.4, 1.0),
             'Dots are models, the line is the median. Name recognition = likelihood after "An NBA player named".')
size_scatter("probe_production", "Probe accuracy (R²)", "How well each model encodes a player's career stats", "t05_probe_size.png",
             (0.2, 0.9), "Dots are models, the line is the median. Linear probe at the player's name.")

# t05b: probe by depth, median + IQR over all models
grid = np.linspace(0, 1, 21); curves = []
for f in Path("out/pipeline").glob("*.npz"):
    z = np.load(f, allow_pickle=True)
    p = z["probe"][:, list(z["probe_targets"]).index("production")]
    curves.append(np.interp(grid, np.linspace(0, 1, len(p)), p))
curves = np.array(curves)
fig, ax = fig_(left=0.13)
ax.fill_between(grid * 100, np.percentile(curves, 25, 0), np.percentile(curves, 75, 0), color=BAR, alpha=0.2, lw=0)
ax.plot(grid * 100, np.median(curves, 0), color=BAR, lw=3)
ax.text(62, np.median(curves, 0)[12] + 0.06, "median of 41 models", fontsize=13, color=INK)
ax.text(62, np.percentile(curves, 25, 0)[12] - 0.09, "middle half of models", fontsize=13, color=INK2)
ax.set_xlabel("Layer depth (% of the way through the model)"); ax.set_ylabel("Probe accuracy (R²)")
ax.set_xlim(0, 100); ax.set_ylim(0, 0.9)
save(fig, "Where in the model a player's stats show up", "t05b_probe_depth.png",
     note="Same probe as before, run at every layer.", source=SRC)

# t07: criteria heatmap
rows = []
for f in sorted(glob.glob("out/deep/*.json")):
    d = json.load(open(f, encoding="utf-8"))
    if d["mc_control"] >= 1:
        rows.append((d["model"].split("/")[-1].replace("-Base", "").replace("-hf", "").replace("-Glimmer", ""), d["mc_criteria"]))
crit = [("peak", "Peak"), ("rings", "Rings"), ("fame", "Fame"), ("finals", "Finals"), ("clutch", "Clutch"),
        ("dominance", "Dominance"), ("cultural", "Culture"), ("scoring", "Scoring"), ("defense", "Defense"),
        ("mvp", "MVPs"), ("all_around", "All-around"), ("longevity", "Longevity")]
M = np.array([[r[1][c] for c, _ in crit] for r in rows])
fig, ax = fig_(left=0.19, right=0.99, bottom=0.22, top=0.8)
cmap = LinearSegmentedColormap.from_list("d", ["#1757ac", "#84b9f3", "#f2f2f2", "#f8b48d", "#c2410c"])
lim = 3
ax.imshow(np.clip(M, -lim, lim), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=10.5,
                color="white" if abs(M[i, j]) > 2.2 else INK)
ax.set_xticks(range(len(crit)), [l for _, l in crit], rotation=40, ha="right", fontsize=12.5)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12.5); ax.grid(False)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
save(fig, "Jordan or LeBron, one criterion at a time", "t07_criteria.png",
     note="Orange: the model prefers Jordan. Blue: LeBron. Numbers are logit differences.",
     source="Multiple-choice prompt, both answer orders averaged. Models that fail a control question are left out.")

# t08: ablation grid, all models
conds = [("none", "Nothing"), ("random", "Random"), ("rings_m", "Rings"), ("production_m", "Stats"),
         ("accolades_m", "Accolades"), ("fame", "Fame")]
order = S.sort_values(["family", "size_b"])
fig, ax = plt.subplots(figsize=(W, 12)); fig.subplots_adjust(left=0.33, right=0.98, top=0.88, bottom=0.03)
for yi, (_, r) in enumerate(order.iloc[::-1].iterrows()):
    for xi, (c, _) in enumerate(conds):
        top = r.goat1 if c == "none" else r[f"{c}_top1"]
        ax.add_patch(Rectangle((xi, yi), 0.94, 0.86, facecolor=PICK.get(top, OTHER_C), edgecolor="none"))
        if top not in PICK:
            ax.text(xi + 0.47, yi + 0.43, top.split()[-1], ha="center", va="center", fontsize=9, color=INK)
ax.set_xlim(0, len(conds)); ax.set_ylim(0, len(order)); ax.xaxis.tick_top()
ax.set_xticks(np.arange(len(conds)) + 0.47, [l for _, l in conds], fontsize=13)
ax.set_yticks(np.arange(len(order)) + 0.43, list(order.model.iloc[::-1]), fontsize=10.5)
ax.grid(False); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
fig.text(0.04, 0.985, "Who is #1 after removing each concept", fontsize=19, weight="bold", color=INK, va="top")
x0 = 0.04
for n, cc in list(PICK.items()) + [("Other (named)", OTHER_C)]:
    fig.patches.append(Rectangle((x0, 0.94), 0.018, 0.012, transform=fig.transFigure, facecolor=cc))
    fig.text(x0 + 0.025, 0.946, n, fontsize=12.5, va="center", color=INK); x0 += 0.235
fig.savefig(OUT / "t08_ablation_grid.png"); plt.close(fig); print("wrote t08_ablation_grid.png")

# t09: head knockout
rows = []
for f in sorted(glob.glob("out/deep/*.json")):
    d = json.load(open(f, encoding="utf-8"))
    s = sum(d["B_attn_dla_by_layer"]) + sum(d["B_mlp_dla"])
    if d["mc_control"] < 1 or abs(s - d["mc_goat"]) > 0.25 * abs(d["mc_goat"]):
        continue
    k = d["B_knockout"]["20"]
    rows.append((d["model"].split("/")[-1].replace("-Base", "").replace("-hf", "").replace("-v0.3", ""), d["mc_goat"], k["random_mean"], k["top"]))
fig, ax = fig_(left=0.1, bottom=0.16)
x = np.arange(len(rows)); w = 0.27
for off, i, col, lab in [(-w, 1, "#555555", "Unchanged"), (0, 2, CTRL, "20 random heads removed"), (w, 3, MJ_C, "Top 20 Jordan heads removed")]:
    ax.bar(x + off, [r[i] for r in rows], width=w * 0.92, color=col, label=lab)
ax.set_xticks(x, [r[0] for r in rows], fontsize=13); ax.grid(axis="x", visible=False)
ax.set_ylabel("Preference for Jordan"); ax.set_ylim(0, 7.8)
ax.legend(frameon=False, fontsize=12.5, loc="upper left", ncol=1)
save(fig, "Removing attention heads", "t09_heads.png",
     note="Heads ranked by how much they push the answer toward Jordan.",
     source="Prompt: 'Who is the greatest basketball player of all time? (A) / (B)'. Logit difference, both orders averaged.")

# t10: Pile counts
c = json.load(open("out/pile_counts.json"))
names = ["Michael Jordan", "LeBron James", "Kobe Bryant", "Magic Johnson", "Bill Russell", "Wilt Chamberlain"]
mentions = np.array([c[n]["alone"] for n in names]) / 1000
goat = np.array([c[n]["GOAT"] + c[n]["greatest of all time"] for n in names])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, H), sharey=True)
fig.subplots_adjust(left=0.25, right=0.95, top=0.7, bottom=0.12, wspace=0.15)
ys = np.arange(len(names))[::-1]
cols = [MJ_C if n == "Michael Jordan" else LBJ_C if n == "LeBron James" else CTRL for n in names]
for ax, v, lab, fmt in [(a1, mentions, "Mentions", "{:.0f}k"), (a2, goat, 'Near "GOAT" or\n"greatest of all time"', "{:.0f}")]:
    ax.barh(ys, v, color=cols, height=0.65)
    for y, xv in zip(ys, v):
        ax.text(xv + v.max() * 0.03, y, fmt.format(xv), va="center", fontsize=13, color=INK)
    ax.set_title(lab, fontsize=14, color=INK, loc="left"); ax.grid(False); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False); ax.set_xlim(0, v.max() * 1.35)
a1.set_yticks(ys, names, fontsize=13)
save(fig, "Pythia's training data", "t10_pile.png",
     note="Counts in the Pile, the text Pythia was trained on.", source="Counted with infini-gram.")

# t11: steering (Pythia-1.4B)
z2 = np.load("out/causal_v2.npz"); al = z2["alphas"]; base = z2["h2h_base"]
fig, ax = fig_(left=0.13, right=0.8)
for (k, lab), col, ls in [(("acc_only", "Accolades"), BAR, "-"), (("prod_only", "Stats"), MJ_C, "-"),
                          (("rings", "Rings"), "#00b894", "-"), (("random", "Random"), CTRL, "--")]:
    sh = (z2[f"h2h_L12_{k}"] - base).mean(1)
    y = np.r_[sh[:3], 0, sh[3:]]; xx = np.r_[al[:3], 0, al[3:]]
    ax.plot(xx, y, color=col, lw=2.5, ls=ls, marker="o", ms=6)
    ax.text(8.5, y[-1], lab, fontsize=13, color=INK, va="center")
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("Steering strength (negative = push away)"); ax.set_ylabel("Change in preference")
save(fig, "Steering a player's representation (Pythia-1.4B)", "t11_steering.png",
     note="Push one player along a concept direction, then ask 'A or B?'.",
     source="Preference = log p(A) - log p(B), averaged over 380 head-to-head pairs.")
