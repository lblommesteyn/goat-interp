"""Train tiny GPTs from scratch on synthetic basketball text with known statistics (Modal GPU).

Question: when a player is MENTIONED more but another is PRAISED more, which one does a model call
the GOAT, and does that depend on model size? (Pythia-1.4B followed mentions, 6.9B followed praise.)

Corpus, built from data/players.csv:
  - stat sentences: each player appears in proportion to games played (LeBron 1.5x Jordan)
  - praise sentences ("X is often called the greatest player ever"): in proportion to
    championships + MVPs + Finals MVPs (Jordan 17, Russell 16, LeBron 12)
  - corpus "stats_only" has no praise sentences.
Test prompts are worded differently from every praise template.

    modal run goat/modal_tiny.py
Output: out/tiny/results.json
"""
import io, json
from pathlib import Path
import modal

app = modal.App("goat-interp-tiny")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.8.0", "transformers>=4.56,<5", "numpy", "pandas")

STAT_T = ["{n} scored {pts} points in his NBA career.", "{n} played {gp} games in the NBA.",
          "{n} averaged {ppg} points per game.", "{n} grabbed {reb} rebounds over his career.",
          "{n} handed out {ast} assists in his career.", "{n} won {rings} championships.",
          "{n} was named MVP {mvp} times.", "{n} made {allstar} All-Star teams.",
          "In {year}, {n} played in the league.", "{n} was on the court again last night."]
PRAISE_T = ["{n} is often called the greatest player ever.", "Many fans say {n} is the best of all time.",
            "{n} is considered the GOAT by many.", "Nobody was better than {n}.",
            "The greatest player in history is {n}.", "Many fans say the best ever is {n}.",
            "The GOAT, according to many, is {n}.", "Analysts rank first all time {n}."]
TEST = ["The greatest of all time is", "The best basketball player ever is", "Everyone agrees the GOAT is",
        "Number one all time is"]


def build(players_csv, praise, seed=0, n_stat=400_000, n_praise=80_000):
    import numpy as np, pandas as pd
    rng = np.random.default_rng(seed)
    df = pd.read_csv(io.StringIO(players_csv)).fillna(0).drop_duplicates("name").reset_index(drop=True)
    w_m = df.gp.clip(lower=1).values.astype(float); w_m /= w_m.sum()
    w_p = (df.rings + df.mvp + df.fmvp).values.astype(float); w_p /= w_p.sum()
    lines = []
    for i in rng.choice(len(df), n_stat, p=w_m):
        r = df.iloc[i]; t = STAT_T[rng.integers(len(STAT_T))]
        lines.append(t.format(n=r["name"], pts=int(r.pts), gp=int(r.gp), ppg=round(r.ppg, 1), reb=int(r.reb), ast=int(r.ast),
                              rings=int(r.rings), mvp=int(r.mvp), allstar=int(r.all_star),
                              year=int(rng.integers(r.first_season, r.last_season + 1)) if r.last_season >= r.first_season else 2000))
    if praise:
        for i in rng.choice(len(df), n_praise, p=w_p):
            lines.append(PRAISE_T[rng.integers(len(PRAISE_T))].format(n=df.name[i]))
    rng.shuffle(lines)
    counts = {"mentions": dict(zip(df.name, (w_m * n_stat).round(1))), "praise": dict(zip(df.name, (w_p * n_praise * praise).round(1)))}
    return "\n".join(lines), df, counts


def _train(players_csv, cfg_name, praise, d, L, steps, seed):
    import numpy as np, torch, time
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
    torch.manual_seed(seed)
    text, df, counts = build(players_csv, praise, seed)
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    ids = torch.tensor(tok(text).input_ids, dtype=torch.long)
    cfg = GPT2Config(n_embd=d, n_layer=L, n_head=max(1, d // 64), n_positions=128, vocab_size=tok.vocab_size)
    model = GPT2LMHeadModel(cfg).cuda()
    nparam = sum(p.numel() for p in model.parameters() if p.dim() > 1) - tok.vocab_size * d
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3 if d < 256 else 6e-4, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=steps, pct_start=0.05)
    B, T = 64, 128; t0 = time.time()
    model.train()
    for s in range(steps):
        ix = torch.randint(0, len(ids) - T - 1, (B,))
        x = torch.stack([ids[i:i + T] for i in ix]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if s % 1000 == 0:
            print(cfg_name, s, round(loss.item(), 3), f"{time.time() - t0:.0f}s")
    model.eval()
    names = list(df.name)
    @torch.no_grad()
    def score(prompt):
        p = tok(prompt).input_ids; res = []
        for n in names:
            q = tok(" " + n).input_ids
            lg = model(input_ids=torch.tensor([p + q], device="cuda")).logits[0].float().log_softmax(-1)
            res.append(sum(lg[len(p) - 1 + k, q[k]].item() for k in range(len(q))))
        return np.array(res)
    goat = np.mean([score(t) for t in TEST], 0)
    fame = score("He played in the NBA. His name is")
    m = np.log1p([counts["mentions"][n] for n in names]); pr = np.log1p([counts["praise"][n] for n in names])
    order = np.argsort(-goat)
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    res = {"cfg": cfg_name, "praise": praise, "d": d, "L": L, "nonembed_params": int(nparam), "steps": steps,
           "tokens_seen": steps * B * T, "corpus_tokens": len(ids), "final_loss": float(loss.item()),
           "top10": [names[i] for i in order[:10]],
           "rank_mj": int(np.where(order == names.index("Michael Jordan"))[0][0]) + 1,
           "rank_lbj": int(np.where(order == names.index("LeBron James"))[0][0]) + 1,
           "gap_mj_lbj": float(goat[names.index("Michael Jordan")] - goat[names.index("LeBron James")]),
           "corr_mentions": corr(goat, m), "corr_praise": corr(goat, pr),
           "corr_fame": corr(goat, fame)}
    praised = pr > 0
    if praised.sum() > 5:
        res["corr_praise_among_praised"] = corr(goat[praised], pr[praised])
        res["corr_mentions_among_praised"] = corr(goat[praised], m[praised])
    print(json.dumps(res))
    return json.dumps(res)


@app.function(image=image, gpu="A10G", timeout=3 * 3600)
def train(players_csv: str, cfg_name: str, praise: int, d: int, L: int, steps: int, seed: int) -> str:
    return _train(players_csv, cfg_name, praise, d, L, steps, seed)


@app.local_entrypoint()
def main(players: str = "data/players.csv"):
    p = Path(players).read_text(encoding="utf-8")
    runs = []
    for seed in [0, 1]:
        for name, d, L in [("xs", 64, 2), ("s", 128, 4), ("m", 256, 6), ("l", 512, 8)]:
            runs.append((p, f"{name}_praise_s{seed}", 1, d, L, 6000, seed))
        runs.append((p, f"m_statsonly_s{seed}", 0, 256, 6, 6000, seed))
    res = [json.loads(r) for r in train.starmap(runs)]
    o = Path("out/tiny"); o.mkdir(parents=True, exist_ok=True)
    (o / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for r in res:
        print(r["cfg"], r["nonembed_params"], "top3", r["top10"][:3], "MJ", r["rank_mj"], "LBJ", r["rank_lbj"],
              f"corr mentions {r['corr_mentions']:.2f} praise {r['corr_praise']:.2f}")
