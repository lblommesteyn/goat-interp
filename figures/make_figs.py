"""Paper-style figures for the X thread. Writes figures/fig*.png (1600x900-ish, 2x DPI).

    .venv/Scripts/python figures/make_figs.py
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score

OUT = Path(__file__).parent
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated, fixed order
CTRL = "#9c9c9c"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 200, "figure.facecolor": "white",
})
TAG = "Pythia-1.4B (deduped), final checkpoint. 1,075 NBA players."


def finish(fig, ax, title, sub, name, foot=TAG):
    fig.text(0.06, 0.95, title, fontsize=18, weight="bold", color=INK, va="top")
    fig.text(0.06, 0.885, sub, fontsize=13, color=INK2, va="top", style="italic")
    fig.subplots_adjust(bottom=0.2)
    fig.text(0.06, 0.025, foot, fontsize=10, color=INK2)
    fig.savefig(OUT / name, bbox_inches=None); plt.close(fig); print("wrote", name)


def render():
    df = pd.read_csv("data/players.csv"); df = df.fillna(df.median(numeric_only=True))
    z2 = np.load("out/causal_v2.npz")

    # Fig 1: the model's GOAT ranking
    g = z2["goat_lp"].mean(0); o = np.argsort(-g)[:12][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.27, right=0.95, top=0.8, bottom=0.14)
    p = np.exp(g[o] - g[o].max())
    ax.barh(range(len(o)), p, color=[C[1] if i >= len(o) - 2 else C[0] for i in range(len(o))], height=0.7)
    ax.set_yticks(range(len(o)), [df.name[k] for k in o]); ax.grid(axis="y", visible=False)
    for i, v in enumerate(p):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=10, color=INK2)
    ax.set_xlabel("probability relative to top answer (avg. of 3 GOAT prompts)"); ax.set_xlim(0, 1.12)
    finish(fig, ax, "Fig. 1  Who does the model think is the GOAT?",
           "LeBron edges Jordan by 1.6%. Steve Nash is #5.", "fig1_goat_ranking.png")

    # Fig 2: probes by layer
    acts = np.load("out/acts/EleutherAI_pythia-1.4b-deduped__step143000.npz")["acts"][:, :, 0].astype(np.float32)
    cv = KFold(5, shuffle=True, random_state=0); rg = np.random.default_rng(0)
    T = [("first_season", "debut year (era)"), ("accolades", "accolades"), ("production", "production (stats)"),
         ("rings", "rings"), ("shuffled", "shuffled labels (control)")]
    R = {k: [] for k, _ in T}
    cache = OUT / "probe_cache.npz"
    if cache.exists():
        R = {k: list(v) for k, v in np.load(cache).items()}
    for L in ([] if cache.exists() else range(acts.shape[0])):
        X = acts[L]; X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        for k, _ in T:
            y = df[k].values.astype(float) if k != "shuffled" else rg.permutation(df.accolades.values)
            R[k].append(r2_score(y, cross_val_predict(RidgeCV(alphas=np.logspace(0, 5, 11)), X, y, cv=cv)))
    np.savez(cache, **R)
    fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.1, right=0.74, top=0.8, bottom=0.14)
    for (k, lab), col in zip(T, C[:4] + [CTRL]):
        ax.plot(R[k], color=col, lw=2, ls="--" if k == "shuffled" else "-")
        ax.text(len(R[k]) - 0.5, R[k][-1], lab, color=INK, fontsize=11, va="center")
    ax.set_xlabel("layer"); ax.set_ylabel("cross-validated $R^2$ (ridge probe)"); ax.set_ylim(-0.03, 0.55)
    finish(fig, ax, "Fig. 2  What's linearly decodable from a player's name?",
           "Era and reputation are encoded more cleanly than stats. Rings barely register.", "fig2_probes.png")

    # Fig 3: fame control
    fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.36, right=0.93, top=0.8, bottom=0.14)
    vals = [0.897, 0.017, 0.015]; labs = ["name recognition\n+ name length", "+ production", "+ accolades"]
    ax.barh([2, 1, 0], vals, color=[CTRL, C[2], C[1]], height=0.6); ax.set_yticks([2, 1, 0], labs)
    ax.grid(axis="y", visible=False); ax.set_xlim(0, 1.05)
    for y, v in zip([2, 1, 0], vals):
        ax.text(v + 0.012, y, f"{v:.3f}" if v > .1 else f"+{v:.3f}", va="center", fontsize=11, color=INK)
    ax.set_xlabel("$R^2$ of the model's GOAT log-prob (incremental for + rows)")
    finish(fig, ax, "Fig. 3  The GOAT score is mostly name recognition",
           'Baseline: log p(name | "An NBA player named"). Stats and accolades add ~1.5% each.', "fig3_fame_control.png")

    # Fig 4: fame-matched ablation ranks
    z3 = np.load("out/causal_v3_1.4b.npz")
    conds = [("none", "no ablation"), ("random", "random direction (control)"), ("rings_m", "rings*"),
             ("production_m", "production*"), ("accolades_m", "accolades*"), ("fame", "fame (name recognition)")]
    players = ["LeBron James", "Michael Jordan", "Kobe Bryant", "Stephen Curry", "Bill Russell"]
    idx = {n: df.index[df.name == n][0] for n in players}
    fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.3, right=0.8, top=0.8, bottom=0.14)
    for yi, (c, lab) in enumerate(conds[::-1]):
        s_ = z3[f"abl_{c}"].mean(0); rk = {k: r + 1 for r, k in enumerate(np.argsort(-s_))}
        for pi, n in enumerate(players):
            ax.scatter(rk[idx[n]], yi + (pi - 2) * 0.1, s=70, color=C[pi], edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_xscale("log"); ax.set_xticks([1, 3, 10, 30, 100, 300], ["#1", "#3", "#10", "#30", "#100", "#300"])
    ax.set_yticks(range(len(conds)), [l for _, l in conds[::-1]]); ax.invert_xaxis()
    ax.set_xlabel("GOAT rank after projecting the direction out of layers 8-24 (log scale)")
    for pi, n in enumerate(players):
        ax.scatter([], [], s=70, color=C[pi], label=n)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=11)
    finish(fig, ax, "Fig. 4  Delete a concept, re-rank the GOAT",
           "Remove fame: LeBron falls to #134. Remove accolades*: Jordan falls to #118.", "fig4_ablation.png",
           foot=TAG + "  *fame-matched: top decile vs. players with equal name recognition.")

    # Fig 5: steering is damage, not a dial
    al = z2["alphas"]; base = z2["h2h_base"]
    fig, ax = plt.subplots(figsize=(8, 4.5)); fig.subplots_adjust(left=0.12, right=0.76, top=0.8, bottom=0.14)
    for (c, lab), col in zip([("acc_only", "accolades - stats"), ("prod_only", "stats - accolades"),
                              ("rings", "rings"), ("random", "random (control)")], C[:3] + [CTRL]):
        y = np.r_[(z2[f"h2h_L12_{c}"] - base).mean(1)[:3], 0, (z2[f"h2h_L12_{c}"] - base).mean(1)[3:]]
        x = np.r_[al[:3], 0, al[3:]]
        ax.plot(x, y, color=col, lw=2, marker="o", ms=6, mec="white", ls="--" if c == "random" else "-")
        ax.text(8.6, y[-1], lab, color=INK, fontsize=11, va="center")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel(r"steering strength $\alpha$ ($\sigma$ units, layer 12, at player A's name)")
    ax.set_ylabel("change in log p(A) - log p(B)")
    finish(fig, ax, "Fig. 5  Steering is damage, not a dial",
           "Pushing either way makes the model like the player less. No signed 'greatness' knob.",
           "fig5_steering.png")


if __name__ == "__main__":
    render()
