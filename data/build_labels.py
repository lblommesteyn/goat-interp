"""Build the player label set: top ~N all-time players with career stats + accolades.

Seed = union of all-time top-K leaders in PTS/REB/AST/STL/BLK/GP (stats.nba.com).
Per player: career totals (PlayerCareerStats) + awards (PlayerAwards).
Output: data/players.csv. Resumable via data/cache/*.json.

    .venv/Scripts/python data/build_labels.py --topx 250
"""
import argparse, json, time
from pathlib import Path
import pandas as pd
from nba_api.stats.endpoints import alltimeleadersgrids, playercareerstats, playerawards

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"; CACHE.mkdir(exist_ok=True)


def cached(key, fn, sleep=0.7, tries=4):
    p = CACHE / f"{key}.json"
    if p.exists():
        return json.loads(p.read_text())
    for i in range(tries):
        try:
            out = fn(); time.sleep(sleep)
            p.write_text(json.dumps(out)); return out
        except Exception as e:  # rate limit / timeout
            print(f"  retry {key} ({e.__class__.__name__})"); time.sleep(5 * (i + 1))
    raise RuntimeError(key)


def seed(topx):
    def f():
        dfs = alltimeleadersgrids.AllTimeLeadersGrids(topx=topx, timeout=60).get_data_frames()
        ids = {}
        for d in dfs:
            for pid, name in zip(d["PLAYER_ID"], d["PLAYER_NAME"]):
                ids[str(pid)] = name
        return ids
    return cached(f"seed_{topx}", f)


AWARD_MAP = {
    "NBA Champion": "rings", "NBA Most Valuable Player": "mvp",
    "NBA Finals Most Valuable Player": "fmvp", "All-NBA": "all_nba",
    "NBA All-Star": "all_star", "NBA Defensive Player of the Year": "dpoy",
    "All-Defensive Team": "all_def", "NBA Rookie of the Year": "roy",
}


def player_row(pid, name):
    def career():
        d = playercareerstats.PlayerCareerStats(player_id=pid, timeout=60).get_normalized_dict()
        return {"tot": d["CareerTotalsRegularSeason"],
                "seasons": sorted({r["SEASON_ID"] for r in d["SeasonTotalsRegularSeason"]})}
    c = cached(f"car_{pid}", career)
    car, seasons = c["tot"], c["seasons"]
    aw = cached(f"aw_{pid}", lambda: playerawards.PlayerAwards(
        player_id=pid, timeout=60).get_normalized_dict()["PlayerAwards"])
    t = car[0] if car else {}
    row = {"player_id": pid, "name": name,
           "first_season": int(seasons[0][:4]) if seasons else None,
           "last_season": int(seasons[-1][:4]) if seasons else None}
    for k in ["GP", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FGA", "FTA"]:
        row[k.lower()] = t.get(k)
    for v in AWARD_MAP.values():
        row[v] = 0
    for a in aw:
        k = AWARD_MAP.get(a["DESCRIPTION"])
        if k:
            row[k] += 1
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--topx", type=int, default=250)
    args = ap.parse_args()
    ids = seed(args.topx)
    print(f"{len(ids)} seed players")
    rows = []
    for i, (pid, name) in enumerate(ids.items()):
        rows.append(player_row(pid, name))
        if i % 25 == 0:
            print(f"{i}/{len(ids)} {name}")
    df = pd.DataFrame(rows)
    gp = df["gp"].clip(lower=1)
    df["ppg"], df["rpg"], df["apg"] = df.pts / gp, df.reb / gp, df.ast / gp
    # Simple production score (no BPM available pre-1974): z-sum of volume + rate.
    z = lambda s: (s - s.mean()) / s.std()
    df["production"] = z(df.pts) + z(df.reb) * .5 + z(df.ast) * .7 + z(df.ppg) + z(df.apg) * .5
    # Accolade score: the "narrative" target.
    df["accolades"] = 4 * df.mvp + 3 * df.fmvp + 1.5 * df.rings + df.all_nba + .3 * df.all_star + df.dpoy
    df.to_csv(ROOT / "players.csv", index=False)
    print(df.sort_values("accolades", ascending=False).head(15)[["name", "rings", "mvp", "all_nba", "production", "accolades"]])


if __name__ == "__main__":
    main()
