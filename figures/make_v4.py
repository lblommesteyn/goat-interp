"""New figures for thread v4 (41 models). Run from repo root:
    PYTHONPATH=figures .venv/Scripts/python figures/make_v4.py
Writes figures/new_*.png; figures/build_thread_figs.sh renames everything to tNN_*.png.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from make_figs import C, CTRL, INK, INK2, finish
from make_sweep import S, FAM, COL, TAG

df = pd.read_csv("data/players.csv")
PICK = {"Michael Jordan": C[1], "LeBron James": C[0], "Kobe Bryant": C[3]}

# --- vote grid: rows = family, columns = size, cell = #1 pick
fams = [f for f in FAM if (S.family == f).any()]
fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.14, right=0.97, top=0.8, bottom=0.2)
for yi, fam in enumerate(fams[::-1]):
    d = S[S.family == fam].sort_values("size_b")
    for xi, (_, r) in enumerate(d.iterrows()):
        col = PICK.get(r.goat1, "#d9d9d9")
        ax.add_patch(Rectangle((xi, yi), 0.92, 0.84, facecolor=col, edgecolor="white"))
        sz = f"{r.size_b:g}B"
        ax.text(xi + 0.46, yi + 0.42, sz, ha="center", va="center", fontsize=8.5,
                color="#0b0b0b" if r.goat1 == "Kobe Bryant" else "white")
ax.set_xlim(0, S.groupby("family").size().max()); ax.set_ylim(0, len(fams))
ax.set_yticks(np.arange(len(fams)) + 0.42, fams[::-1], fontsize=10.5); ax.set_xticks([])
ax.grid(False); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
for i, (n, c) in enumerate(PICK.items()):
    ax.add_patch(Rectangle((0.02 + i * 0.22, -0.17), 0.025, 0.05, transform=ax.transAxes, facecolor=c, clip_on=False))
    k = (S.goat1 == n).sum()
    ax.text(0.052 + i * 0.22, -0.145, f"{n} ({k})", transform=ax.transAxes, fontsize=10.5, va="center", color=INK)
finish(fig, ax, "41 language models vote for the NBA GOAT",
       "Jordan wins 36. Every model that disagrees is 3B or smaller.", "t03_vote.png", foot=TAG)

# --- probe by relative depth (production), family medians
fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.1, right=0.8, top=0.8)
grid = np.linspace(0, 1, 21)
for fam in fams:
    curves = []
    for _, r in S[S.family == fam].iterrows():
        z = np.load(next(Path("out/pipeline").glob(f"*_{r.model}.npz")), allow_pickle=True)
        p = z["probe"][:, list(z["probe_targets"]).index("production")]
        curves.append(np.interp(grid, np.linspace(0, 1, len(p)), p))
    m = np.median(curves, 0)
    ax.plot(grid, m, color=COL[fam], lw=2, ls="--" if fam == "Qwen3.6+" else "-", label=fam)
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=10.5)
ax.set_xlabel("relative depth in the network (0 = embeddings, 1 = last layer)")
ax.set_ylabel("probe $R^2$ (career production)"); ax.set_xlim(0, 1)
finish(fig, ax, "Where models store a player's stats",
       "Stats become readable in the first 30-40% of layers, then plateau. Muse, Qwen3.5+ and Mistral plateau highest.", "t05b_probe_depth.png",
       foot="Median over each family's models. " + TAG)

# --- ablation grid, all 41
conds = [("none", "none"), ("random", "random"), ("rings_m", "rings*"), ("production_m", "stats*"),
         ("accolades_m", "accolades*"), ("fame", "fame")]
order = S.sort_values(["family", "size_b"])
fig, ax = plt.subplots(figsize=(8, 10)); fig.subplots_adjust(left=0.3, right=0.97, top=0.9, bottom=0.08)
for yi, (_, r) in enumerate(order.iloc[::-1].iterrows()):
    for xi, (c, _) in enumerate(conds):
        top = r.goat1 if c == "none" else r[f"{c}_top1"]
        col = PICK.get(top, "#d9d9d9")
        ax.add_patch(Rectangle((xi, yi), 0.94, 0.86, facecolor=col, edgecolor="white"))
        if top not in PICK:
            ax.text(xi + 0.47, yi + 0.43, top.split()[-1], ha="center", va="center", fontsize=6.5, color=INK)
ax.set_xlim(0, len(conds)); ax.set_ylim(0, len(order))
ax.set_xticks(np.arange(len(conds)) + 0.47, [l for _, l in conds], fontsize=10.5)
ax.xaxis.tick_top()
ax.set_yticks(np.arange(len(order)) + 0.43, [m for m in order.model.iloc[::-1]], fontsize=8)
ax.grid(False); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
fig.text(0.06, 0.975, "Who is #1 after deleting each concept? All 41 models", fontsize=16, weight="bold", color=INK, va="top")
fig.text(0.06, 0.95, "Orange = Jordan, blue = LeBron, yellow = Kobe, gray = someone else (named).",
         fontsize=11.5, color=INK2, va="top", style="italic")
fig.text(0.06, 0.02, "*fame-matched direction. Projected out of the residual stream, middle-to-last layers.", fontsize=9.5, color=INK2)
fig.savefig("figures/t08_ablation_grid.png"); plt.close(fig); print("wrote t08_ablation_grid.png")

# --- Pile counts
c = json.load(open("out/pile_counts.json"))
names = sorted(c, key=lambda n: -(c[n]["GOAT"] + c[n]["greatest of all time"]))[:8]
mentions = np.array([c[n]["alone"] for n in names]) / 1000
goat = np.array([c[n]["GOAT"] + c[n]["greatest of all time"] for n in names])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4.5), sharey=True); fig.subplots_adjust(left=0.24, right=0.95, top=0.8, wspace=0.12)
ys = np.arange(len(names))[::-1]
for ax, v, col, lab, fmt in [(a1, mentions, CTRL, "mentions (thousands)", "{:.0f}k"), (a2, goat, C[1], 'near "GOAT" / "greatest of all time"', "{:.0f}")]:
    ax.barh(ys, v, color=[C[1] if n == "Michael Jordan" else C[0] if n == "LeBron James" else CTRL for n in names], height=0.65)
    for y, x in zip(ys, v):
        ax.text(x * 1.02, y, fmt.format(x), va="center", fontsize=9.5, color=INK)
    ax.set_xlabel(lab, fontsize=10.5); ax.grid(axis="y", visible=False); ax.set_xlim(0, v.max() * 1.25)
a1.set_yticks(ys, names)
finish(fig, a1, "What Pythia read: mentions vs. greatness",
       "LeBron is mentioned 1.5x more. Jordan sits next to 'GOAT' 1.7x more.", "t10_pile.png",
       foot="Counts in the Pile (Pythia's training corpus) via infini-gram. Co-occurrence = same window.")
