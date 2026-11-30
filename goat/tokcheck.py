"""Item 1: is the GOAT pick a tokenization artifact? Re-rank with the name's prior removed.

raw  = mean log P(name | GOAT prompt)                       (what we reported)
pmi  = raw - mean log P(name | neutral NBA prompt)          (how much MORE likely in a GOAT context)
Counts Jordan #1 and LeBron-after-ablation flips under both, for all 41 models in out/pipeline.
"""
import glob, json, numpy as np, os
rows = []
for f in sorted(glob.glob("out/pipeline/*.npz")):
    z = np.load(f, allow_pickle=True); names = list(z["names"])
    mj, lbj = names.index("Michael Jordan"), names.index("LeBron James")
    neu = z["neutral"].mean(0)
    r = {"model": os.path.basename(f)[:-4]}
    for tag, base in [("raw", 0), ("pmi", neu)]:
        s = z["goat"].mean(0) - base
        r[f"{tag}_top"] = names[int(np.argmax(s))]; r[f"{tag}_gap"] = float(s[mj] - s[lbj])
        for c in ["accolades_m", "production_m", "rings_m", "random"]:
            if f"abl_{c}" in z.files:
                a = z[f"abl_{c}"].mean(0) - base
                r[f"{tag}_{c}_top"] = names[int(np.argmax(a))]
    rows.append(r)
json.dump(rows, open("out/followup/tokcheck.json", "w"), indent=1)
n = len(rows)
for tag in ["raw", "pmi"]:
    mjw = [r for r in rows if r[f"{tag}_top"] == "Michael Jordan"]
    print(f"{tag}: Jordan #1 in {len(mjw)}/{n}; LeBron #1 in {sum(r[f'{tag}_top']=='LeBron James' for r in rows)}")
    for c in ["accolades_m", "production_m", "rings_m", "random"]:
        k = sum(r.get(f"{tag}_{c}_top") == "LeBron James" for r in mjw)
        print(f"   ablate {c}: LeBron #1 in {k}/{len(mjw)} Jordan models")
print("pmi tops:", sorted({r['pmi_top'] for r in rows}))
