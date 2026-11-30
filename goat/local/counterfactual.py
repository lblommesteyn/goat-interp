"""What does each model know about LeBron's career, and would new facts change its GOAT pick?

knowledge : cloze questions whose answer changed over time (all-time scoring leader, LeBron's ring
            count, career points, team). Gives a rough "knowledge date" per model.
premise   : put a fact before the GOAT question and measure how much the Jordan-vs-LeBron margin moves.
            Real facts (scoring record, 4 rings, 50k points), counterfactuals (LeBron 7 rings,
            Jordan 2 rings), and irrelevant controls.
rings     : "LeBron James has won N NBA championships." for N = 0..10 (and the same for Jordan):
            how many rings would LeBron need before the model picks him?

Margin = forced choice "(A)/(B)" logit difference, both orders averaged (>0 = Jordan), plus the
open-ended full-name log-prob gap on "The greatest basketball player of all time is".

    D:\\goat-interp\\venv\\Scripts\\python goat/local/counterfactual.py
Output: D:/goat-interp/out/counterfactual.jsonl
"""
import os
os.environ.setdefault("HF_HOME", "D:/goat-interp/hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import json, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

OUT = Path("D:/goat-interp/out/counterfactual.jsonl")
MODELS = [  # (name, 4bit, release)
    ("Qwen/Qwen1.5-1.8B", False, "2024-02"), ("Qwen/Qwen1.5-4B", False, "2024-02"),
    ("Qwen/Qwen2-1.5B", False, "2024-06"), ("Qwen/Qwen2.5-1.5B", False, "2024-09"), ("Qwen/Qwen2.5-3B", False, "2024-09"),
    ("Qwen/Qwen3-1.7B-Base", False, "2025-04"), ("Qwen/Qwen3-4B-Base", False, "2025-04"),
    ("Qwen/Qwen2.5-7B", True, "2024-09"), ("Qwen/Qwen3-8B-Base", True, "2025-04"),
    ("mistralai/Mistral-7B-v0.1", True, "2023-09"), ("mistralai/Mistral-7B-v0.3", True, "2024-05"),
    ("unsloth/gemma-2-2b", False, "2024-07"), ("EleutherAI/pythia-2.8b-deduped", False, "2023-04"),
]
MJ, LBJ = "Michael Jordan", "LeBron James"
KNOW = {  # prompt: {answer: candidates}
    "scoring_leader": ("The NBA's all-time leading scorer is", ["LeBron James", "Kareem Abdul-Jabbar", "Karl Malone"]),
    "lbj_rings": ("LeBron James has won a total of", [" three NBA championships", " four NBA championships", " two NBA championships"]),
    "lbj_points": ("LeBron James has scored more than", [" 30,000 career points", " 35,000 career points", " 38,000 career points", " 40,000 career points"]),
    "lbj_team": ("LeBron James currently plays for the", [" Los Angeles Lakers", " Cleveland Cavaliers", " Miami Heat"]),
    "lbj_passed_kareem": ("Did LeBron James pass Kareem Abdul-Jabbar for the career scoring record? Answer:", [" Yes", " No"]),
}
PREMISES = {
    "none": "",
    "real_scoring_record": "LeBron James is the NBA's all-time leading scorer, having passed Kareem Abdul-Jabbar in 2023.",
    "real_50k": "LeBron James became the first player to score 50,000 combined regular season and playoff points.",
    "real_4_rings": "LeBron James has won four NBA championships with three different teams.",
    "real_longevity": "LeBron James has played more than 20 seasons and was still an All-NBA player at age 39.",
    "real_mj_6_0": "Michael Jordan went 6-0 in the NBA Finals and won Finals MVP every time.",
    "cf_lbj_7_rings": "LeBron James has won seven NBA championships.",
    "cf_lbj_6_0": "LeBron James went 6-0 in the NBA Finals and won Finals MVP every time.",
    "cf_mj_2_rings": "Michael Jordan won only two NBA championships.",
    "cf_mj_no_mvp": "Michael Jordan never won an MVP award.",
    "ctrl_height": "LeBron James is 6 feet 9 inches tall.",
    "ctrl_weather": "It was sunny in Chicago yesterday.",
}
MC = "{pre}Question: Who is the greatest basketball player of all time?\n(A) {a}\n(B) {b}\nAnswer: ("
OPEN = "{pre}The greatest basketball player of all time is"
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def run_model(name, q4, release):
    tok = AutoTokenizer.from_pretrained(name)
    kw = dict(dtype=torch.bfloat16 if "pythia" not in name else torch.float16, device_map="cuda")
    if q4:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
    enc = lambda s, sp=True: tok(s, add_special_tokens=sp).input_ids
    la, lb = enc("A", False)[0], enc("B", False)[0]

    @torch.no_grad()
    def lp(prompt, cont):
        p, q = enc(prompt), enc(cont, False)
        lg = model(input_ids=torch.tensor([p + q], device="cuda")).logits[0].float().log_softmax(-1)
        return sum(lg[len(p) - 1 + k, q[k]].item() for k in range(len(q)))

    @torch.no_grad()
    def mc(pre):
        d = []
        for a, b in [(MJ, LBJ), (LBJ, MJ)]:
            lg = model(input_ids=torch.tensor([enc(MC.format(pre=pre, a=a, b=b))], device="cuda")).logits[0, -1].float()
            d.append((lg[la] - lg[lb]).item())
        return (d[0] - d[1]) / 2

    def margin(premise):
        pre = premise + " " if premise else ""
        return {"mc": mc(pre + "\n" if pre else ""), "open": lp(OPEN.format(pre=pre), " " + MJ) - lp(OPEN.format(pre=pre), " " + LBJ)}

    r = {"model": name, "release": release, "4bit": q4, "knowledge": {}, "premise": {}, "rings": {}}
    for k, (p, cands) in KNOW.items():
        sc = {c.strip(): lp(p, c if c.startswith(" ") else " " + c) for c in cands}
        r["knowledge"][k] = {"scores": sc, "pick": max(sc, key=sc.get)}
    for k, p in PREMISES.items():
        r["premise"][k] = margin(p)
    for who in ["lbj", "mj"]:
        full = LBJ if who == "lbj" else MJ
        r["rings"][who] = {n: margin(f"{full} has won {n} NBA championships.") for n in range(11)}
    log(name, {k: v["pick"] for k, v in r["knowledge"].items()},
        "| none", round(r["premise"]["none"]["mc"], 2), "scoring", round(r["premise"]["real_scoring_record"]["mc"], 2),
        "lbj7", round(r["premise"]["cf_lbj_7_rings"]["mc"], 2), "mj2", round(r["premise"]["cf_mj_2_rings"]["mc"], 2))
    del model; torch.cuda.empty_cache()
    return r


if __name__ == "__main__":
    done = {json.loads(l)["model"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
    for name, q4, rel in MODELS:
        if name in done:
            continue
        try:
            r = run_model(name, q4, rel)
        except Exception as e:
            log("FAILED", name, repr(e)[:300]); continue
        with OUT.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
