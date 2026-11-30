"""Item 2: training-data counts for all 1,075 players (infini-gram API), Pile and Dolma.
Resumable: out/followup/counts_<index>.jsonl.   python goat/pile_counts_all.py v4_piletrain_llama
"""
import json, sys, time, urllib.request
from pathlib import Path
import pandas as pd
INDEX = sys.argv[1]
PHRASES = ["greatest of all time", "GOAT", "greatest player", "best player ever", "greatest basketball player"]
out = Path(f"out/followup/counts_{INDEX}.jsonl")
done = {json.loads(l)["name"] for l in out.read_text().splitlines()} if out.exists() else set()
names = list(dict.fromkeys(pd.read_csv("data/players.csv").name))

def count(q):
    req = urllib.request.Request("https://api.infini-gram.io/", method="POST",
        data=json.dumps({"index": INDEX, "query_type": "count", "query": q}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "research-script"})
    for i in range(4):
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=60).read())
            return None if "error" in r else r.get("count")
        except Exception:
            time.sleep(3 * (i + 1))
    return None

for n in names:
    if n in done: continue
    row = {"name": n, "alone": count(n)}
    for p in PHRASES: row[p] = count(f"{n} AND {p}")
    with out.open("a") as fh: fh.write(json.dumps(row) + "\n")
print("done", INDEX)
