"""Per-layer concept directions in RAW residual space (difference of means), for steering/ablation.

dir = mean(top decile) - mean(rest), unit-normalized. sigma = population std of the
projection onto dir (steering strengths are expressed in sigma units).
Random control directions are drawn per layer with the same seed.

    .venv/Scripts/python goat/directions.py out/acts/EleutherAI_pythia-1.4b-deduped__step143000.npz
"""
import sys
import numpy as np, pandas as pd

CONCEPTS = {"accolades": "accolades", "production": "production", "rings": "rings"}


def main(path, out="out/directions.npz", players="data/players.csv"):
    z = np.load(path)
    acts = z["acts"][:, :, 0].astype(np.float32)  # [L+1, P, d]
    df = pd.read_csv(players)
    assert list(df.name) == list(z["names"])
    fame = z["neutral"].mean(0) if "neutral" in z.files else np.load("out/causal_v2.npz")["neutral_lp"].mean(0)
    np.savez(out, **compute(acts, df, fame))
    print("wrote", out)


def compute(acts, df, fame):
    """acts [L, P, d] float32; df players; fame [P] neutral-prompt logprob. Returns {name_dir, name_sigma}."""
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
        print(c, "positives", int(top.sum()), "sigma@L20", round(float(sig[-1]), 2))
    # Orthogonalized: what accolades carries beyond production, and vice versa.
    for c, o in [("acc_only", ("accolades", "production")), ("prod_only", ("production", "accolades"))]:
        a, b = res[o[0] + "_dir"], res[o[1] + "_dir"]
        d = a - (a * b).sum(1, keepdims=True) * b
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
        res[f"{c}_dir"] = d
        res[f"{c}_sigma"] = np.array([(acts[L] @ d[L]).std() for L in range(acts.shape[0])])
        print(c, "sigma@L20", round(float(res[f"{c}_sigma"][-5]), 2))
    # Fame-matched: pair each top player with the non-top player closest in name recognition
    # (log p(name | "An NBA player named"...)), so the direction can't just be "famous".
    ftop = fame >= np.quantile(fame, 0.9)
    for c, col in [("fame", None)] + [(k + "_m", v) for k, v in CONCEPTS.items()]:
        if col is None:
            top = ftop
            match = None
        else:
            y = df[col].fillna(0).values
            top = y >= np.quantile(y, 0.9) if col != "rings" else y >= 1
            pool = np.where(~top)[0]
            match = pool[np.abs(fame[pool][None, :] - fame[top][:, None]).argmin(1)]
            print(f"{c}: fame gap top-vs-matched {fame[top].mean() - fame[match].mean():+.2f} "
                  f"(unmatched {fame[top].mean() - fame[~top].mean():+.2f})")
        dirs, sig = [], []
        for L in range(acts.shape[0]):
            d = (acts[L, top] - acts[L, match]).mean(0) if match is not None else acts[L, top].mean(0) - acts[L, ~top].mean(0)
            d /= np.linalg.norm(d) + 1e-8
            dirs.append(d); sig.append((acts[L] @ d).std())
        res[f"{c}_dir"], res[f"{c}_sigma"] = np.stack(dirs), np.array(sig)
    M = acts.shape[0] * 5 // 6
    for a in ["accolades", "production", "rings"]:
        print(f"L{M} cos({a}_m, fame) = {float(res[a+'_m_dir'][M] @ res['fame_dir'][M]):.3f}   "
              f"cos({a}, fame) = {float(res[a+'_dir'][M] @ res['fame_dir'][M]):.3f}")
    print(f"L{M} cos(accolades_m, production_m) = {float(res['accolades_m_dir'][M] @ res['production_m_dir'][M]):.3f}")
    r = rng.standard_normal(res["accolades_dir"].shape).astype(np.float32)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    res["random_dir"] = r
    res["random_sigma"] = np.array([(acts[L] @ r[L]).std() for L in range(acts.shape[0])])
    # cosine between concepts (are accolades and production the same direction?)
    for a, b in [("accolades", "production"), ("accolades", "rings"), ("production", "rings")]:
        print(f"cos({a},{b})@L-5 = {float(res[a+'_dir'][-5] @ res[b+'_dir'][-5]):.3f}")
    return res


if __name__ == "__main__":
    main(*sys.argv[1:])
