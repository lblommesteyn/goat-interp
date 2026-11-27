"""Summarize out/deep/*.json.    .venv/Scripts/python goat/summarize_deep.py"""
import json
from pathlib import Path
import numpy as np

KEYWORDS = {
    "rings": ["championship", "rings", "titles", "six"], "peak": ["peak", "prime", "best player in"],
    "longevity": ["longevity", "years", "seasons", "career length", "still"], "scoring": ["scor", "points"],
    "finals": ["finals"], "clutch": ["clutch", "big moments", "game-winner"], "defense": ["defens", "two-way"],
    "all_around": ["all-around", "rebound", "assist", "statistic", "stats"], "mvp": ["mvp"],
    "dominance": ["dominan", "unstoppable"], "cultural": ["cultur", "global", "brand", "shoe", "icon", "popular"],
}

for f in sorted(Path("out/deep").glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    print("=" * 100); print(d["model"])
    w = {k: v for k, v in sorted(d["A_weights"].items(), key=lambda x: -x[1]) if v > 0.02}
    print(f"A  GOAT ranking ~ {w}   (fit R2 {d['A_r2']:.2f})")
    print(f"   default top5: {d['A_goat_top5']}")
    crit = d["mc_criteria"]
    print("   forced choice MJ(+) vs LBJ(-) by criterion: " + ", ".join(f"{k} {v:+.1f}" for k, v in crit.items()))
    print(f"   MC control (Russell>Barkley rings, should be +): {d['mc_control']:+.2f}   MC GOAT: {d['mc_goat']:+.2f}")
    print(f"C  paraphrases favoring MJ: {d['C_frac_mj']:.0%} of 20 (median gap {np.median(d['C_paraphrase_gap']):+.2f})")
    lens = np.array(d["B_logit_lens"]); L = len(lens)
    flip = next((i for i in range(L) if all(np.sign(lens[j]) == np.sign(lens[-1]) for j in range(i, L))), None)
    attn, mlp = np.array(d["B_attn_dla_by_layer"]), np.array(d["B_mlp_dla"])
    print(f"B  logit lens settles on final sign at layer {flip}/{L}; attn total {attn.sum():+.2f}, MLP total {mlp.sum():+.2f}")
    print(f"   top MJ heads (layer,head,dla): {d['B_top_mj_heads'][:5]}")
    print(f"   top MLP layers: {[(int(i), round(float(mlp[i]), 2)) for i in np.argsort(-np.abs(mlp))[:4]]}")
    print("   knockout: " + ", ".join(f"k={k}: top {v['top']:+.2f} vs random {v['random_mean']:+.2f}±{v['random_sd']:.2f}" for k, v in d["B_knockout"].items()))
    for who, txt in d["D_because"].items():
        tags = [k for k, ws in KEYWORDS.items() if any(x in txt.lower() for x in ws)]
        print(f"D  '{who}, because' -> {txt.strip()[:130]!r}  tags={tags}")
    if "D_chat" in d:
        txt = d["D_chat"]; tags = [k for k, ws in KEYWORDS.items() if any(x in txt.lower() for x in ws)]
        print(f"D  chat -> {txt.strip()[:300]!r}  tags={tags}")
