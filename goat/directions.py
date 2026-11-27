"""Per-layer concept directions in RAW residual space (difference of means), for steering/ablation.

dir = mean(top decile) - mean(rest), unit-normalized. sigma = population std of the
projection onto dir (steering strengths are expressed in sigma units).
Random control directions are drawn per layer with the same seed.

    .venv/Scripts/python goat/directions.py out/acts/EleutherAI_pythia-1.4b-deduped__step143000.npz
"""
import sys
import numpy as np, pandas as pd

CONCEPTS = {"accolades": "accolades", "production": "production", "rings": "rings"}


def main(path, players="data/players.csv", out="out/directions.npz"):
    z = np.load(path)
    acts = z["acts"][:, :, 0].astype(np.float32)  # [L+1, P, d]
    df = pd.read_csv(players)
    assert list(df.name) == list(z["names"])
    res, rng = {}, np.random.default_rng(0)
    for c, col in CONCEPTS.items():
        y = df[col].fillna(0).values
        top = y >= np.quantile(y, 0.9) if c != "rings" else y >= 1  # ~top decile; rings: any ring
        dirs, sig = [], []
        for L in range(acts.shape[0]):
            d = acts[L, top].mean(0) - acts[L, ~top].mean(0)
            d /= np.linalg.norm(d) + 1e-8
            dirs.append(d); sig.append((acts[L] @ d).std())
        res[f"{c}_dir"], res[f"{c}_sigma"] = np.stack(dirs), np.array(sig)
        print(c, "positives", int(top.sum()), "sigma@L20", round(float(sig[20]), 2))
    # Orthogonalized: what accolades carries beyond production, and vice versa.
    for c, o in [("acc_only", ("accolades", "production")), ("prod_only", ("production", "accolades"))]:
        a, b = res[o[0] + "_dir"], res[o[1] + "_dir"]
        d = a - (a * b).sum(1, keepdims=True) * b
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
        res[f"{c}_dir"] = d
        res[f"{c}_sigma"] = np.array([(acts[L] @ d[L]).std() for L in range(acts.shape[0])])
        print(c, "sigma@L20", round(float(res[f"{c}_sigma"][20]), 2))
    r = rng.standard_normal(res["accolades_dir"].shape).astype(np.float32)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    res["random_dir"] = r
    res["random_sigma"] = np.array([(acts[L] @ r[L]).std() for L in range(acts.shape[0])])
    # cosine between concepts (are accolades and production the same direction?)
    for a, b in [("accolades", "production"), ("accolades", "rings"), ("production", "rings")]:
        print(f"cos({a},{b})@L20 = {float(res[a+'_dir'][20] @ res[b+'_dir'][20]):.3f}")
    np.savez(out, **res)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
