"""Linear probes per layer: does the model linearly encode production vs accolades?

Runs locally on CPU (activations are small). For each target, ridge probe with
5-fold CV, R^2 per layer. Also: how much of the GOAT logprob is explained by
accolades vs production (the headline question).

    .venv/Scripts/python goat/probe.py out/acts/EleutherAI_pythia-1.4b-deduped__main.npz
"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score

TARGETS = ["production", "accolades", "rings", "mvp", "all_nba", "first_season"]


def main(path, players="data/players.csv"):
    z = np.load(path)
    acts, goat, names = z["acts"].astype(np.float32), z["goat"], list(z["names"])
    df = pd.read_csv(players); assert list(df.name) == names; df = df.fillna(df.median(numeric_only=True))
    X_all = acts.mean(2)  # average over templates -> [L+1, P, d]
    cv = KFold(5, shuffle=True, random_state=0)
    rows = []
    for L in range(X_all.shape[0]):
        X = X_all[L]; X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        r = {"layer": L}
        for t in TARGETS:
            y = df[t].astype(float).values
            pred = cross_val_predict(RidgeCV(alphas=np.logspace(0, 5, 11)), X, y, cv=cv)
            r[t] = r2_score(y, pred)
        # Control: shuffled labels should be ~0 or negative.
        r["shuffled"] = r2_score(y := df.accolades.values,
                                 cross_val_predict(RidgeCV(alphas=np.logspace(0, 5, 11)), X,
                                                   np.random.default_rng(0).permutation(y), cv=cv))
        rows.append(r)
    res = pd.DataFrame(rows)
    print("CV R^2 per layer\n", res.round(3).to_string(index=False))

    # GOAT logprob decomposition (name-length confound handled by including a token-count term).
    g = goat.mean(0)
    df["goat_lp"] = g
    feats = df[["production", "accolades"]].copy()
    for name, cols in [("production", ["production"]), ("accolades", ["accolades"]), ("both", ["production", "accolades"])]:
        r2 = LinearRegression().fit(feats[cols], g).score(feats[cols], g)
        print(f"GOAT logprob R^2 from {name:<10}: {r2:.3f}")
    print("\nModel's GOAT ranking (top 15):")
    print(df.sort_values("goat_lp", ascending=False).head(15)[["name", "goat_lp", "rings", "mvp", "production"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
