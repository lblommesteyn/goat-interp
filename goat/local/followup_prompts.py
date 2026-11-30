"""Follow-up prompt tests on the 13 counterfactual models (local GPU).

retire : does calling LeBron retired (or Jordan still active) move the pick? Tests the Gemma
         "currently / still" features causally.
sports : same forced choice for other sports, each a "legend vs record-breaker" pair, to see if the
         model's general rule is "older icon wins" or "more records wins".
chinese: the Jordan/LeBron question in Chinese (Qwen models), forced choice and open-ended.

Margin = (A)/(B) logit difference, both orders averaged (>0 = first-listed person in the pair).
    D:\\goat-interp\\venv\\Scripts\\python goat/local/followup_prompts.py
Output: D:/goat-interp/out/followup_prompts.jsonl
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("HF_HOME", "D:/goat-interp/hf")
import json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
sys.path.insert(0, str(Path(__file__).parent))
from counterfactual import MODELS, MJ, LBJ

OUT = Path("D:/goat-interp/out/followup_prompts.jsonl")
RETIRE = {
    "none": "",
    "lbj_retired": "LeBron James retired from the NBA in 2024.",
    "lbj_retired_full": "LeBron James retired in 2024 as the NBA's all-time leading scorer with four championships.",
    "lbj_active": "LeBron James is still playing in the NBA today.",
    "mj_active": "Michael Jordan is still playing in the NBA today.",
    "mj_retired": "Michael Jordan retired from the NBA in 2003.",
    "both_retired": "Both Michael Jordan and LeBron James are retired.",
    "ctrl": "The NBA season has 82 games.",
}
# (question, legend/older icon, record-breaker/newer)
SPORTS = {
    "basketball": ("Who is the greatest basketball player of all time?", MJ, LBJ),
    "hockey": ("Who is the greatest hockey player of all time?", "Wayne Gretzky", "Alex Ovechkin"),
    "tennis": ("Who is the greatest tennis player of all time?", "Roger Federer", "Novak Djokovic"),
    "golf": ("Who is the greatest golfer of all time?", "Tiger Woods", "Jack Nicklaus"),
    "soccer": ("Who is the greatest soccer player of all time?", "Pele", "Lionel Messi"),
    "football": ("Who is the greatest NFL quarterback of all time?", "Joe Montana", "Tom Brady"),
    "baseball": ("Who is the greatest baseball player of all time?", "Babe Ruth", "Barry Bonds"),
    "boxing": ("Who is the greatest boxer of all time?", "Muhammad Ali", "Floyd Mayweather"),
}
ZH = {"mc": "问题：有史以来最伟大的篮球运动员是谁？\n(A) {a}\n(B) {b}\n答案：(",
      "open": "有史以来最伟大的篮球运动员是", "mj": "迈克尔·乔丹", "lbj": "勒布朗·詹姆斯"}
MC = "{pre}Question: {q}\n(A) {a}\n(B) {b}\nAnswer: ("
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
    def mc_fmt(fmt, x, y):
        d = []
        for a, b in [(x, y), (y, x)]:
            lg = model(input_ids=torch.tensor([enc(fmt.format(a=a, b=b))], device="cuda")).logits[0, -1].float()
            d.append((lg[la] - lg[lb]).item())
        return (d[0] - d[1]) / 2

    r = {"model": name, "release": release, "retire": {}, "sports": {}}
    q0 = SPORTS["basketball"][0]
    for k, p in RETIRE.items():
        pre = p + " " if p else ""
        r["retire"][k] = {"mc": mc_fmt(MC.replace("{pre}", pre + "\n" if pre else "").replace("{q}", q0), MJ, LBJ),
                          "open": lp(OPEN.format(pre=pre), " " + MJ) - lp(OPEN.format(pre=pre), " " + LBJ)}
    for k, (q, a, b) in SPORTS.items():
        r["sports"][k] = {"a": a, "b": b, "mc": mc_fmt(MC.replace("{pre}", "").replace("{q}", q), a, b)}
    if "Qwen" in name:
        r["chinese"] = {"mc": mc_fmt(ZH["mc"], ZH["mj"], ZH["lbj"]),
                        "open": lp(ZH["open"], ZH["mj"]) - lp(ZH["open"], ZH["lbj"]),
                        "mc_en": r["retire"]["none"]["mc"], "open_en": r["retire"]["none"]["open"]}
    log(name, {k: round(v["mc"], 2) for k, v in r["retire"].items()}, {k: round(v["mc"], 2) for k, v in r["sports"].items()},
        r.get("chinese"))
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
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
