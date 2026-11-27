# goat-interp

Who do language models think the NBA GOAT is, and why? Mechanistic interpretability across 41
open-weight LMs (every Qwen generation 0.5B-35B, Mistral/Ministral, GLM-4, Muse-Glimmer-30B, Pythia).

## Findings
- Jordan is #1 in 36 of 41 models. Only sub-4B models pick LeBron (2) or Kobe (3).
- Name recognition explains ~90% of the GOAT score in 0.5B models and 55-70% at 27-35B.
- Linear probes at the player-name token recover career production at R² ~0.3 (0.5B) to 0.7-0.8 (27-35B).
- Projecting out a fame-matched "accolades" direction makes LeBron #1 in 24 of 36 Jordan-first models
  (stats 16, rings 11, fame 13, random direction 1).
- Forced choice per criterion: models give Jordan peak, rings and fame; several give LeBron longevity.
- In Qwen1.5-7B, Qwen3-8B and GLM-4-9B, ~20 late attention heads carry 60-75% of the forced-choice Jordan
  preference, but they are not GOAT-specific: knocking them out roughly halves the margin on every
  forced-choice question, including "capital of France" and "7 times 8". They attend to "Answer: (" and
  the letters, not the names: generic answer-letter movers (`out/circuit/heads_*.json`).
- Causal tracing (noise the "Michael Jordan" tokens, restore one piece at a time): the preference comes
  back when early-to-mid MLPs at Jordan's last name token are restored, the same place "Bulls" and
  "six rings" are recalled. In GLM-4-9B noising the name flips the pick to LeBron (`out/circuit/trace_*.json`).
- Gemma-2-2B (Gemma Scope SAEs, Neuronpedia labels) also picks Jordan. Pro-Jordan features at the answer
  position: "unrivalled/unparalleled", "Hall of Fame/inducted", "famous/iconic", "record". Pro-LeBron:
  a "GOAT/LeBron/superstar" feature and "currently/still" tense features. Removing the top 5 pro-Jordan
  features at layer 22 makes LeBron #1; 10 random active features do not. A circuit-tracer attribution
  graph agrees: zeroing its top 10 " Michael" features flips the pick (`out/circuit/gemma_gemma.json`).
- Tiny GPTs (0.1M-25M params) trained from scratch on synthetic text: with stats sentences only, the
  "GOAT" pick is random. Add praise sentences and the GOAT score follows praise counts (r 0.6-0.76) far
  more than mention counts (r 0.3-0.5), at every size. No Pythia-style size switch at these scales; the
  top pick wanders among the most-praised players (`out/tiny/results.json`, `goat/modal_tiny.py`).
- Pile (Pythia's corpus): LeBron is mentioned 1.5x more, Jordan co-occurs with "GOAT"/"greatest" 1.7x more.
- Didn't work: steering (damage, not a dial); decomposing the GOAT score into criterion weights.

Every figure is in `figures/`.

## Layout
- `data/build_labels.py` -> `data/players.csv`: 1,075 players, career totals + awards (stats.nba.com)
- `goat/modal_pipeline.py`: per-model extraction, probes, fame-matched directions, ablations (Modal GPU)
- `goat/modal_deep.py`: criteria, logit lens, head attribution + knockout, paraphrases, stated reasons
- `goat/modal_circuit.py`: head patching/attention/specificity, causal tracing, Gemma SAE + attribution graph
- `goat/modal_tiny.py`: tiny GPTs trained on synthetic stats vs praise text
- `goat/pile_counts.py`: Pile co-occurrence counts via infini-gram
- `goat/summarize_sweep.py`, `goat/summarize_deep.py`: tables; `figures/make_final.py`: every figure
- `out/`: per-model results (`pipeline/*.npz`, `deep/*.json`, `sweep_summary.csv`)

## Run
    .venv/Scripts/python data/build_labels.py --topx 250
    bash goat/sweep.sh            # models in goat/sweep_models.txt
    bash goat/deep.sh             # models in goat/deep_models.txt
    .venv/Scripts/python goat/summarize_sweep.py
    .venv/Scripts/python figures/make_final.py

Figures are named by tweet order (`tNN_*.png`); superseded ones are in `figures/archive/`.

## Gotcha
`from_pretrained(revision=...)` silently loaded final weights for Pythia checkpoints; extraction pins
the commit and logs a param checksum. Pythia `step36000` safetensors on the Hub are the final weights.
