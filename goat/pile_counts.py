"""E. Training-data counts in the Pile (Pythia's corpus) via the public infini-gram API.

Counts each name alone and co-occurring (same window) with greatness phrases.
    .venv/Scripts/python goat/pile_counts.py
"""
import json, time, urllib.request
INDEX = "v4_piletrain_llama"
NAMES = ["Michael Jordan", "LeBron James", "Kobe Bryant", "Magic Johnson", "Larry Bird", "Kareem Abdul-Jabbar",
         "Bill Russell", "Wilt Chamberlain", "Tim Duncan", "Shaquille O'Neal", "Stephen Curry", "Kevin Durant", "Steve Nash"]
PHRASES = ["greatest of all time", "GOAT", "greatest player", "best player ever", "championship", "MVP"]


def count(q):
    req = urllib.request.Request("https://api.infini-gram.io/", method="POST",
                                 data=json.dumps({"index": INDEX, "query_type": "count", "query": q}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "goat-interp-research"})
    for i in range(3):
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=60).read())
            if "error" in r:
                return None
            return r.get("count")
        except Exception:
            time.sleep(2 * (i + 1))
    return None


out = {}
for n in NAMES:
    row = {"alone": count(n)}
    for p in PHRASES:
        row[p] = count(f"{n} AND {p}")
    out[n] = row
    print(n, row, flush=True)
json.dump(out, open("out/pile_counts.json", "w"), indent=1)
