"""Tiny GPTs on synthetic basketball text, local GPU. Causal test of "praise decides the GOAT".

Mentions always follow games played (LeBron 1.5x Jordan). Praise sentences follow
championships + MVPs + Finals MVPs, with three corpora:
  real   : Jordan 17, LeBron 12 (as in the data)
  swap   : Jordan and LeBron praise weights swapped
  equal  : both set to 17
If the GOAT pick follows praise, Jordan should beat LeBron in "real" and lose in "swap".

    D:\\goat-interp\\venv\\Scripts\\python goat/local/tiny_local.py --out D:/goat-interp/out/tiny
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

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
SIZES = {"xs": (64, 2), "s": (128, 4), "m": (256, 6), "l": (512, 8)}  # xl dropped: >4h per run on the 3080
MJ, LBJ = "Michael Jordan", "LeBron James"


def build(df, corpus, seed, n_stat=400_000, n_praise=80_000):
    rng = np.random.default_rng(seed)
    w_m = df.gp.clip(lower=1).values.astype(float); w_m /= w_m.sum()
    p = (df.rings + df.mvp + df.fmvp).values.astype(float)
    i_mj, i_lbj = df.index[df.name == MJ][0], df.index[df.name == LBJ][0]
    if corpus == "swap":
        p[i_mj], p[i_lbj] = p[i_lbj], p[i_mj]
    elif corpus == "equal":
        p[i_lbj] = p[i_mj]
    w_p = p / p.sum()
    lines = []
    for i in rng.choice(len(df), n_stat, p=w_m):
        r = df.iloc[i]; t = STAT_T[rng.integers(len(STAT_T))]
        yr = int(rng.integers(r.first_season, r.last_season + 1)) if r.last_season >= r.first_season else 2000
        lines.append(t.format(n=r["name"], pts=int(r.pts), gp=int(r.gp), ppg=round(r.ppg, 1), reb=int(r.reb),
                              ast=int(r.ast), rings=int(r.rings), mvp=int(r.mvp), allstar=int(r.all_star), year=yr))
    for i in rng.choice(len(df), n_praise, p=w_p):
        lines.append(PRAISE_T[rng.integers(len(PRAISE_T))].format(n=df.name[i]))
    rng.shuffle(lines)
    return "\n".join(lines), w_m * n_stat, w_p * n_praise


def run(df, tok, corpus, size, seed, steps):
    torch.manual_seed(seed)
    text, mentions, praise = build(df, corpus, seed)
    ids = torch.tensor(tok(text).input_ids, dtype=torch.long, device="cuda")
    d, L = SIZES[size]
    model = GPT2LMHeadModel(GPT2Config(n_embd=d, n_layer=L, n_head=max(1, d // 64), n_positions=128,
                                       vocab_size=tok.vocab_size)).cuda()
    nparam = sum(p.numel() for p in model.parameters() if p.dim() > 1) - tok.vocab_size * d
    lr = 1e-3 if d < 256 else (6e-4 if d < 768 else 3e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    B, T = 64, 128; t0 = time.time(); model.train()
    names = list(df.name)
    traj_names = list(dict.fromkeys([MJ, LBJ] + [names[i] for i in np.argsort(-praise)[:30]] + [names[i] for i in np.argsort(-mentions)[:30]]))
    traj_ix = [names.index(n) for n in traj_names]
    traj = []
    def quick_eval(step):
        model.eval()
        with torch.no_grad():
            sc = np.zeros(len(traj_names))
            for t in TEST:
                p = tok(t).input_ids
                for j, n in enumerate(traj_names):
                    q = tok(" " + n).input_ids
                    lg = model(input_ids=torch.tensor([p + q], device="cuda")).logits[0].float().log_softmax(-1)
                    sc[j] += sum(lg[len(p) - 1 + k, q[k]].item() for k in range(len(q))) / len(TEST)
        lm_, lp_ = np.log1p(mentions[traj_ix]), np.log1p(praise[traj_ix])
        traj.append({"step": step, "gap_mj_lbj": float(sc[0] - sc[1]), "top": traj_names[int(np.argmax(sc))],
                     "corr_mentions": float(np.corrcoef(sc, lm_)[0, 1]), "corr_praise": float(np.corrcoef(sc, lp_)[0, 1])})
        model.train()
    evals = set(np.unique(np.geomspace(50, steps, 16).astype(int)))
    for s in range(steps):
        if s in evals:
            quick_eval(s)
        ix = torch.randint(0, len(ids) - T - 1, (B,))
        x = ids[ix.cuda()[:, None] + torch.arange(T, device="cuda")]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    quick_eval(steps)
    model.eval()
    cids = [tok(" " + n).input_ids for n in names]

    @torch.no_grad()
    def score(prompt, Bs=128):
        p = tok(prompt).input_ids; n0 = len(p); res = []
        for s0 in range(0, len(cids), Bs):
            chunk = cids[s0:s0 + Bs]; Tm = n0 + max(map(len, chunk))
            x = torch.full((len(chunk), Tm), tok.eos_token_id, device="cuda")
            for b, q in enumerate(chunk):
                x[b, :n0 + len(q)] = torch.tensor(p + q)
            lg = model(input_ids=x).logits.float().log_softmax(-1)
            for b, q in enumerate(chunk):
                res.append(lg[b, n0 - 1 + torch.arange(len(q)), torch.tensor(q)].sum().item())
        return np.array(res)
    goat = np.mean([score(t) for t in TEST], 0)
    order = np.argsort(-goat)
    rank = lambda n: int(np.where(order == names.index(n))[0][0]) + 1
    lm, lp = np.log1p(mentions), np.log1p(praise)
    r = {"corpus": corpus, "size": size, "seed": seed, "params": int(nparam), "loss": float(loss.item()),
         "secs": round(time.time() - t0), "top5": [names[i] for i in order[:5]], "rank_mj": rank(MJ), "rank_lbj": rank(LBJ),
         "gap_mj_lbj": float(goat[names.index(MJ)] - goat[names.index(LBJ)]),
         "corr_mentions": float(np.corrcoef(goat, lm)[0, 1]), "corr_praise": float(np.corrcoef(goat, lp)[0, 1]),
         "trajectory": traj}
    print(json.dumps(r), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/goat-interp/out/tiny")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = out / "results.jsonl"
    done = {(j["corpus"], j["size"], j["seed"]) for j in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    df = pd.read_csv("data/players.csv").fillna(0).drop_duplicates("name").reset_index(drop=True)
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    for seed in range(a.seeds):
        for size in SIZES:
            for corpus in ["real", "swap"]:
                if (corpus, size, seed) in done:
                    continue
                r = run(df, tok, corpus, size, seed, a.steps)
                with f.open("a") as fh:
                    fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
