"""Analyze out/causal.npz: fame-controlled GOAT ranking, steering effects, ablation re-ranks.

    .venv/Scripts/python goat/analyze_causal.py
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression

import sys
z = np.load(sys.argv[1] if len(sys.argv) > 1 else "out/causal_v2.npz")
df = pd.read_csv("data/players.csv")
df["goat_lp"] = z["goat_lp"].mean(0)
df["neutral_lp"] = z["neutral_lp"].mean(0)
df["n_tokens"] = z["n_tokens"]
df["pmi"] = df.goat_lp - df.neutral_lp

print("=== 1. Fame / name-length control ===")
def r2(cols, y):
    X = df[cols].values
    return LinearRegression().fit(X, df[y]).score(X, df[y])
for y in ["goat_lp", "pmi"]:
    print(f"{y}: R2 controls-only={r2(['n_tokens', 'neutral_lp'], y):.3f}")
    for f in ["production", "accolades"]:
        full, ctrl = r2(['n_tokens', 'neutral_lp', f], y), r2(['n_tokens', 'neutral_lp'], y)
        print(f"   + {f:<10} R2={full:.3f}  (incremental {full - ctrl:+.3f})")
    both = r2(['n_tokens', 'neutral_lp', 'production', 'accolades'], y)
    print(f"   + both       R2={both:.3f}")
print("\nTop 15 by PMI (GOAT-ness beyond raw name frequency):")
print(df.sort_values("pmi", ascending=False).head(15)[["name", "pmi", "goat_lp", "rings", "mvp", "production"]].round(2).to_string(index=False))

print("\n=== 2. Steering, norm-matched (shift in logp(A)-logp(B), nats; steered at A's name) ===")
base, al = z["h2h_base"], z["alphas"]
pairs = list(z["h2h_pairs"]); j = pairs.index("Michael Jordan|LeBron James")
print(f"base MJ-first LeBron-vs-MJ: {base[j]:+.2f} (positive = MJ preferred)")
for SL in [12, 20]:
    print(f"-- layer {SL}   alpha: " + "  ".join(f"{a:>6}" for a in al) + "   flip@+8  MJ@+8  MJ@-8")
    for c in ["acc_only", "prod_only", "rings", "random"]:
        h = z[f"h2h_L{SL}_{c}"]; sft = (h - base).mean(1)
        flip = ((h[-1] > 0) != (base > 0)).mean()
        print(f"   {c:<10}       " + "  ".join(f"{v:>6.2f}" for v in sft) + f"   {flip:6.1%}  {h[-1, j]:+.2f}  {h[0, j]:+.2f}")

print("\n=== 3. Ablation re-rank by raw GOAT logprob (layers 8-24) ===")
idx = lambda n: df.index[df.name == n][0]
b0 = z["abl_none"].mean(0)
for c in ["none", "rings", "accolades", "acc_only", "prod_only", "random"]:
    s_ = z[f"abl_{c}"].mean(0); o = np.argsort(-s_); rk = {k: r + 1 for r, k in enumerate(o)}
    print(f"{c:<10} r={np.corrcoef(s_, b0)[0, 1]:.3f} top6: " + ", ".join(df.name[k] for k in o[:6]))
    print("           " + "  ".join(f"{n} #{rk[idx(n)]}" for n in ["LeBron James", "Michael Jordan", "Bill Russell", "Kobe Bryant", "Stephen Curry"]))
