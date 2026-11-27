"""Ablation rank table for a causal_v3 npz.  usage: ablation_table.py out/causal_v3_1.4b.npz"""
import sys, numpy as np, pandas as pd
z = np.load(sys.argv[1]); df = pd.read_csv("data/players.csv")
P = ["LeBron James", "Michael Jordan", "Kobe Bryant", "Stephen Curry", "Bill Russell", "Kareem Abdul-Jabbar", "Magic Johnson"]
idx = {n: df.index[df.name == n][0] for n in P}
b0 = z["abl_none"].mean(0)
rows = []
for k in [f for f in z.files if f.startswith("abl_")]:
    s = z[k].mean(0); rk = {i: r + 1 for r, i in enumerate(np.argsort(-s))}
    rows.append({"ablate": k[4:], "r_vs_none": round(float(np.corrcoef(s, b0)[0, 1]), 3),
                 **{n.split()[-1]: rk[idx[n]] for n in P}, "top3": ", ".join(df.name[i] for i in np.argsort(-s)[:3])})
print(pd.DataFrame(rows).to_string(index=False))
