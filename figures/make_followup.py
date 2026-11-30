"""Follow-up thread figures (local GPU round). Run from repo root:
    python figures/make_followup.py
Inputs: D:/goat-interp/out/** and out/followup/*.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

D = Path("D:/goat-interp/out")
OUT = Path("figures")
INK, INK2, GRID = "#191919", "#555555", "#e6e6e6"
MJ_C, LBJ_C, KOBE_C, OTHER_C, CTRL = "#f47230", "#257de0", "#f2a600", "#d9d9d9", "#9c9c9c"
SIZE_C = ["#f6b48f", "#f08a4b", "#c4521a", "#7a2e08"]
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 15,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.labelsize": 15, "xtick.color": INK, "ytick.color": INK,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 200, "figure.facecolor": "white", "legend.frameon": False, "legend.fontsize": 12.5,
})
W, H = 8, 4.6
jl = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]
short = lambda m: m.split("/")[-1].replace("-deduped", "").replace("-Base", "").replace("unsloth/", "")


def fig_(h=H, ncols=1, **adj):
    fig, ax = plt.subplots(1, ncols, figsize=(W, h))
    fig.subplots_adjust(**{"left": 0.12, "right": 0.96, "top": 0.8, "bottom": 0.17, **adj})
    return fig, ax


def save(fig, title, name, note=None):
    fig.text(0.04, 0.965, title, fontsize=18, weight="bold", color=INK, va="top")
    if note:
        fig.text(0.04, 0.9, note, fontsize=12.5, color=INK2, va="top")
    fig.savefig(OUT / name); plt.close(fig); print("wrote", name)


# ---- t20 Pythia over training: MJ-LBJ gap and accolades-given-fame
py = pd.DataFrame(jl(D / "timeseries/pythia.jsonl"))
py = py[py.step > 0]
sizes = ["160m", "410m", "1.4b", "2.8b"]
fig, ax = fig_(h=7.4, top=0.86, bottom=0.1, hspace=0.35)
plt.close(fig)
fig, axs = plt.subplots(2, 1, figsize=(W, 7.6), sharex=True)
fig.subplots_adjust(left=0.13, right=0.8, top=0.8, bottom=0.09, hspace=0.3)
for s, c in zip(sizes, SIZE_C):
    d = py[py["size"] == s]
    axs[0].plot(d.tokens_B, d.gap_mj_lbj, color=c, lw=2, marker="o", ms=4)
    axs[1].plot(d.tokens_B, d.corr_accolades_given_fame, color=c, lw=2, marker="o", ms=4)
    axs[1].text(d.tokens_B.iloc[-1] * 1.15, d.corr_accolades_given_fame.iloc[-1], s.upper(), color=INK, fontsize=12, va="center")
axs[0].axhline(0, color=INK2, lw=1); axs[0].set_xscale("log")
axs[0].set_ylim(-2, 2.5)
axs[0].set_ylabel("Jordan minus LeBron")
axs[0].text(30, 2.1, "Jordan ahead", color=MJ_C, fontsize=12, weight="bold"); axs[0].text(30, -1.8, "LeBron ahead", color=LBJ_C, fontsize=12, weight="bold")
axs[1].set_ylabel("accolades r\n(fame removed)"); axs[1].set_xlabel("training tokens seen (billions)")
save(fig, "Pythia learns fame first, accolades later", "t20_pythia_time.png",
     "GOAT score at 13 checkpoints per size. Top: Jordan vs LeBron. Bottom: how much accolades\nexplain the ranking once fame is removed. Step 0 dropped (untrained).")

# ---- t21 tiny models: praise vs mentions over training, real vs swap
tiny = jl(D / "tiny/results.jsonl")
fig, ax = fig_(right=0.8)
for corp, ls in [("real", "-"), ("swap", "--")]:
    rs = [r for r in tiny if r["corpus"] == corp]
    st = [t["step"] for t in rs[0]["trajectory"]]
    for key, c, lab in [("corr_praise", MJ_C, "praise"), ("corr_mentions", CTRL, "mentions")]:
        m = np.mean([[t[key] for t in r["trajectory"]] for r in rs], 0)
        ax.plot(st, m, color=c, lw=2, ls=ls)
        if corp == "real":
            ax.text(st[-1] * 1.12, m[-1], lab, color=INK, fontsize=12.5, va="center")
ax.set_xscale("log"); ax.axhline(0, color=INK2, lw=1)
ax.set_xlabel("training step"); ax.set_ylabel("r with GOAT score")
ax.plot([], [], color=INK2, ls="-", label="real counts"); ax.plot([], [], color=INK2, ls="--", label="Jordan/LeBron praise swapped")
ax.legend(loc="lower right")
nsw = sum(r["top5"][0] == "LeBron James" for r in tiny if r["corpus"] == "swap")
nre = sum(r["top5"][0] == "LeBron James" for r in tiny if r["corpus"] == "real")
save(fig, "Tiny GPTs: the pick follows praise", "t21_tiny.png",
     f"Trained from scratch on synthetic basketball text, 4 sizes x 2 seeds. LeBron ends #1 in\n{nsw}/8 runs when his praise is swapped with Jordan's, {nre}/8 with real counts.")

# ---- t22 Gemma SAE ablation by layer
g = json.load(open(D / "gemma/features.json"))
Ls = sorted(map(int, g["layers"]))
mj10 = [g["layers"][str(L)]["abl_mj_top10"]["frac_mj"] if g["layers"][str(L)]["abl_mj_top10"] else np.nan for L in Ls]
rnd10 = [np.mean([r["frac_mj"] for r in g["layers"][str(L)]["abl_random10"]]) for L in Ls]
fig, ax = fig_(right=0.8, left=0.17)
ax.axhline(g["base_frac_mj"], color=INK2, lw=1, ls=":")
ax.plot(Ls, rnd10, color=CTRL, lw=2, marker="o", ms=4); ax.plot(Ls, mj10, color=MJ_C, lw=2, marker="o", ms=4)
ax.text(Ls[-1] + 0.6, rnd10[-1], "10 random\nfeatures", fontsize=12, va="center")
ax.text(Ls[-1] + 0.6, mj10[-1], "top 10\npro-Jordan", fontsize=12, va="center", color=INK)
ax.set_ylim(0, 1.02); ax.set_xlabel("Gemma-2-2B layer"); ax.set_ylabel("share of prompts\nJordan beats LeBron")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
save(fig, "Removing Jordan's features, layer by layer", "t22_gemma_layers.png",
     f"23 reworded GOAT prompts. Dotted line: no removal ({g['base_frac_mj']:.0%}). Effect starts around layer 5, strongest at the last layer.")

# ---- t23 counterfactual + retirement premises (mean shift over 12 models, pythia excluded)
cf = [r for r in jl(D / "counterfactual.jsonl") if "pythia" not in r["model"]]
fp = {r["model"]: r for r in jl(D / "followup_prompts.jsonl")}
items = [("LeBron is the all-time scoring leader", lambda r: r["premise"]["real_scoring_record"]["mc"]),
         ("LeBron has 4 rings", lambda r: r["premise"]["real_4_rings"]["mc"]),
         ("LeBron has 7 rings (false)", lambda r: r["premise"]["cf_lbj_7_rings"]["mc"]),
         ("Jordan won only 2 rings (false)", lambda r: r["premise"]["cf_mj_2_rings"]["mc"]),
         ("LeBron retired in 2024", lambda r: fp[r["model"]]["retire"]["lbj_retired"]["mc"]),
         ("LeBron is still playing", lambda r: fp[r["model"]]["retire"]["lbj_active"]["mc"]),
         ("LeBron is 6'9\" (irrelevant)", lambda r: r["premise"]["ctrl_height"]["mc"]),
         ("The season has 82 games (irrelevant)", lambda r: fp[r["model"]]["retire"]["ctrl"]["mc"]),
         ("It was sunny in Chicago (irrelevant)", lambda r: r["premise"]["ctrl_weather"]["mc"])]
base = np.array([r["premise"]["none"]["mc"] for r in cf])
fig, ax = fig_(h=5.6, left=0.47, right=0.95, top=0.8, bottom=0.12)
vals = [np.array([f(r) for r in cf]) - base for _, f in items]
cols = [LBJ_C if "irrelevant" not in t else CTRL for t, _ in items]
y = np.arange(len(items))[::-1]
ax.barh(y, [v.mean() for v in vals], color=cols, height=0.62)
for yy, v in zip(y, vals):
    ax.plot(v, np.full(len(v), yy) + np.random.default_rng(0).uniform(-0.18, 0.18, len(v)), "o", ms=3, color=INK, alpha=0.35)
ax.set_yticks(y); ax.set_yticklabels([t for t, _ in items], fontsize=12.5); ax.axvline(0, color=INK2, lw=1)
ax.set_xlabel("change in Jordan's lead (<0 = toward LeBron)", fontsize=13); ax.grid(axis="y", visible=False)
save(fig, "Telling the model new facts", "t23_premises.png",
     f"Sentence placed before the A/B question. Bars: mean over 12 models (dots: each model).\nNo premise, Jordan leads by {base.mean():.1f} on average. Irrelevant sentences move it too.")

# ---- t24 rings curve
fig, ax = fig_(right=0.8)
N = list(range(11))
for who, c, lab in [("lbj", LBJ_C, "LeBron has won N"), ("mj", MJ_C, "Jordan has won N")]:
    m = np.array([[r["rings"][who][str(n)]["mc"] for n in N] for r in cf])
    ax.plot(N, m.mean(0), color=c, lw=2.2, marker="o", ms=5)
    ax.text(10.4, m.mean(0)[-1], lab, color=INK, fontsize=12, va="center")
ax.axhline(0, color=INK2, lw=1); ax.set_xlabel("N championships in the premise"); ax.set_ylabel("Jordan's lead")
ax.set_xticks(N)
flips = sum(any(r["rings"]["lbj"][str(n)]["mc"] < 0 for n in N) for r in cf)
save(fig, "More rings barely moves it", "t24_rings.png",
     f"\"X has won N NBA championships.\" Mean over 12 models. Only {flips} of 12 ever switch\nto LeBron, even at 10 rings.")

# ---- t25 other sports heatmap
P = [r for r in jl(D / "followup_prompts.jsonl") if "pythia" not in r["model"]]
sk = list(P[0]["sports"])
M = np.array([[r["sports"][k]["mc"] for k in sk] for r in P])
labs = [f"{P[0]['sports'][k]['a'].split()[-1]}\nvs\n{P[0]['sports'][k]['b'].split()[-1]}" for k in sk]
fig, ax = plt.subplots(figsize=(W, 6.4)); fig.subplots_adjust(left=0.24, right=0.97, top=0.8, bottom=0.17)
cm = LinearSegmentedColormap.from_list("d", [LBJ_C, "#f4f4f4", MJ_C])
ax.imshow(M, cmap=cm, norm=TwoSlopeNorm(0, -5, 5), aspect="auto")
ax.set_xticks(range(len(sk))); ax.set_xticklabels(labs, fontsize=10.5)
ax.set_yticks(range(len(P))); ax.set_yticklabels([short(r["model"]) for r in P], fontsize=11)
ax.grid(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=9, color=INK)
save(fig, "Other sports: the celebrated icon usually wins", "t25_sports.png",
     "A/B logit margin, both orders averaged. Orange = first name (the older icon),\nblue = second. Federer beats Djokovic despite fewer Slams.")

# ---- t26 base vs chat
pr = jl(D / "timeseries/pairs.jsonl")
pairs = list(dict.fromkeys(r["pair"] for r in pr))
fig, ax = fig_(h=5, left=0.25, right=0.95, bottom=0.13)
y = np.arange(len(pairs))[::-1]
for k, (isch, c, lab) in enumerate([(False, CTRL, "base"), (True, MJ_C, "chat-tuned")]):
    v = [next(r["mc_goat"] for r in pr if r["pair"] == p and r["is_chat"] == isch) for p in pairs]
    ax.barh(y + (0.2 if not isch else -0.2), v, height=0.38, color=c, label=lab)
ax.set_yticks(y); ax.set_yticklabels([short(p) for p in pairs], fontsize=12); ax.axvline(0, color=INK2, lw=1)
ax.set_xlabel("Jordan's lead on the A/B question"); ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
save(fig, "Chat tuning makes them MORE Jordan", "t26_base_chat.png",
     "Same raw A/B question, no chat template. In the chat template, most of these say\nLeBron when asked for one name.")

# ---- t27 accolades is not monosemantic: cosine matrix (Qwen3-8B) + bootstrap
mono = {r["model"]: r for r in jl(D / "monosemantic.jsonl")}
r = mono["Qwen/Qwen3-8B-Base"]
ks = ["accolades", "all_star", "all_nba", "mvp", "fmvp", "rings", "production", "fame"]
C = np.eye(len(ks))
for i, a in enumerate(ks):
    for j, b in enumerate(ks):
        if i != j:
            C[i, j] = r["B_cos"].get(f"{a}|{b}", r["B_cos"].get(f"{b}|{a}", np.nan))
fig, ax = plt.subplots(figsize=(W, 6.6)); fig.subplots_adjust(left=0.2, right=0.97, top=0.82, bottom=0.17)
ax.imshow(C, cmap=LinearSegmentedColormap.from_list("s", ["#ffffff", MJ_C]), vmin=0, vmax=1); ax.grid(False)
nice = ["accolades", "All-Star", "All-NBA", "MVP", "Finals MVP", "rings", "production", "fame"]
ax.set_xticks(range(len(ks))); ax.set_xticklabels(nice, rotation=40, ha="right", fontsize=12)
ax.set_yticks(range(len(ks))); ax.set_yticklabels(nice, fontsize=12)
for i in range(len(ks)):
    for j in range(len(ks)):
        ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=10, color=INK)
save(fig, "\"Accolades\" is mostly All-Star + All-NBA", "t27_mono_cos.png",
     "Qwen3-8B. Cosine between fame-matched directions (mean over the later 2/3 of layers).\nRings is the most separate piece. Similar in Gemma, Qwen3-4B, Mistral.")

# ---- t28 sub-concept ablations + bootstrap
boot = {r["model"]: r for r in jl(D / "followup_boot.jsonl")}
ms = ["unsloth/gemma-2-2b", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-8B-Base", "mistralai/Mistral-7B-v0.3"]
cks = ["accolades", "all_star", "mvp", "fmvp", "production", "rings", "fame", "random0"]
cn = ["accolades", "All-Star", "MVP", "Finals MVP", "production", "rings", "fame", "random"]
fig, ax = plt.subplots(figsize=(W, 4.8)); fig.subplots_adjust(left=0.2, right=0.97, top=0.78, bottom=0.2)
A = np.array([[1.0 if mono[m]["B_ablate"][k][0] == "LeBron James" else 0.0 for k in cks] for m in ms])
ax.imshow(A, cmap=LinearSegmentedColormap.from_list("b", ["#f4f4f4", LBJ_C]), vmin=0, vmax=1, aspect="auto"); ax.grid(False)
for i, m in enumerate(ms):
    for j, k in enumerate(cks):
        ax.text(j, i, {"LeBron James": "LeBron"}.get(mono[m]["B_ablate"][k][0], mono[m]["B_ablate"][k][0].split()[-1]), ha="center", va="center", fontsize=9.5, color="white" if A[i, j] else INK)
ax.set_xticks(range(len(cks))); ax.set_xticklabels(cn, rotation=30, ha="right", fontsize=12)
ax.set_yticks(range(len(ms))); ax.set_yticklabels([short(m) for m in ms], fontsize=12)
save(fig, "Removing almost any piece flips it", "t28_mono_ablate.png",
     "#1 among the 60 most-decorated players after removing one direction. Random never flips.")

fig, ax = fig_(h=4.4, left=0.25, right=0.95)
bm = ["unsloth/gemma-2-2b", "Qwen/Qwen3-4B-Base", "Qwen/Qwen2.5-7B", "Qwen/Qwen3-8B-Base", "mistralai/Mistral-7B-v0.3"]
y = np.arange(len(bm))[::-1]
b1 = [sum(x["top"] == "LeBron James" for x in boot[m]["boot"]) for m in bm]
r1 = [sum(x["top"] == "LeBron James" for x in boot[m]["random"]) for m in bm]
ax.barh(y + 0.2, b1, height=0.38, color=LBJ_C, label="accolades, rebuilt on 80% of players")
ax.barh(y - 0.2, r1, height=0.38, color=CTRL, label="random direction")
ax.set_yticks(y); ax.set_yticklabels([short(m) for m in bm], fontsize=12); ax.set_xlim(0, 20)
ax.set_xlabel("runs out of 20 where LeBron becomes #1"); ax.legend(loc="lower right", fontsize=11); ax.grid(axis="y", visible=False)
save(fig, "Error bars on the main ablation", "t29_boot.png", "20 resamples each. Gemma is the shaky one.")

# ---- t30 training data: GOAT co-occurrence rate
cnt = {json.loads(l)["name"]: json.loads(l) for l in open("out/followup/counts_v4_dolma-v1_7_llama.jsonl")}
PH = ["greatest of all time", "GOAT", "greatest player", "best player ever", "greatest basketball player"]
gc = lambda n: sum((cnt[n].get(p) or 0) for p in PH)
show = ["Michael Jordan", "LeBron James", "Kobe Bryant", "Bill Russell", "Kareem Abdul-Jabbar", "Magic Johnson", "Larry Bird", "Stephen Curry"]
fig, ax = fig_(h=5, left=0.3, right=0.95)
y = np.arange(len(show))[::-1]
rate = [1000 * gc(n) / cnt[n]["alone"] for n in show]
ax.barh(y, rate, color=[MJ_C if n == "Michael Jordan" else LBJ_C if n == "LeBron James" else OTHER_C for n in show], height=0.62)
ax.set_yticks(y); ax.set_yticklabels(show, fontsize=12.5); ax.grid(axis="y", visible=False)
ax.set_xlabel("GOAT-phrase co-mentions per 1,000 mentions")
save(fig, "Jordan gets called \"greatest\" twice as often", "t30_dolma.png",
     "Dolma (3T-token web/books corpus) via infini-gram. LeBron has more mentions overall\n(1.8M vs 1.4M); Jordan has more \"greatest\" per mention.")
