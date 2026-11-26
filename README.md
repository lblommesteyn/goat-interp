# goat-interp

Does an LLM hold an internal "player greatness" variable, and is it built from
production (stats) or narrative (rings, MVPs, media volume)?

## Pipeline
1. `data/build_labels.py`: all-time leaders seed (stats.nba.com) -> career totals + awards -> `data/players.csv`
2. `goat/modal_extract.py`: Pythia (open data + training checkpoints) on Modal A10G; residual
   stream at the player-name token for every layer, plus GOAT-prompt logprobs.
3. `goat/probe.py`: ridge probes per layer (production vs accolades vs era, shuffled control),
   and how much of the model's GOAT preference each explains.

## Next
- Causal: steer along the probe direction, check whether head-to-head GOAT prompts flip.
- Ablate the "rings" direction and re-rank.
- Checkpoint sweep: when does greatness become linearly decodable?
- Phase 2: train small stats-only / narrative-only / both models from scratch (pcslurm) and compare.

## Run
    .venv/Scripts/python data/build_labels.py --topx 250
    .venv/Scripts/modal run goat/modal_extract.py --revisions main
    .venv/Scripts/python goat/probe.py out/acts/EleutherAI_pythia-1.4b-deduped__main.npz

## Gotcha
Pythia-1.4b-deduped `step36000` (and `.bin` loading generally, under transformers 5.x) loads FINAL
weights. Extraction pins the branch commit, loads safetensors, and logs a param checksum; reject any
checkpoint whose checksum equals main (170.901). Verified distinct: step8000 78.73, step72000 133.17.
