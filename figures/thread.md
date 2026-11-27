# X thread: goat-interp

Images: one per tweet, in figures/. Post order below.

---

**1/**
I asked 5 language models who the NBA GOAT is, then opened them up to see *why* they answer the way they do.

Every model 6.9B+ says Jordan. But delete one concept from inside the model and the crown goes to LeBron. 🧵

[fig0_cross_model_goat.png]

**2/**
Setup:
- 1,075 NBA players, labeled from stats.nba.com: career production (pts/reb/ast) and accolades (MVPs, Finals MVPs, rings, All-NBA, All-Star, DPOY)
- 5 open-weight models: Pythia-1.4B, Pythia-6.9B, Qwen3-8B, GLM-4-9B, Muse-Glimmer-30B
- GOAT score = log p(name | "The greatest basketball player of all time is"), averaged over 3 prompts

**3/**
Only the smallest model (Pythia-1.4B) picks LeBron, by 1.6%. It also has Steve Nash at #5.

Every bigger model: Jordan #1, LeBron #2. Then Kobe, Magic, Kareem, Wilt, Russell depending on the model.

**4/**
Obvious confound: fame. Famous players get named more, period.

So I measured name recognition: log p(name | "An NBA player named").

In Pythia-1.4B it explains 90% of the GOAT score. In Muse-30B only 55%, while stats + accolades add 8x more (0.17 vs 0.02).

Small models vote on fame. Big ones look at the résumé.

[fig3x_cross_model_fame.png]

**5/**
What do the models actually know about a player from the name alone?

Linear probes on the residual stream at the name token. Bigger models encode everything better: era R² 0.48 → 0.93, career production 0.34 → 0.83, rings 0.10 → 0.48.

Shuffled-label control ≈ 0 for every model.

[fig6_cross_model_probes.png]

**6/**
Probes are correlation. For causation: build a direction for each concept, project it out of the residual stream (middle-to-last layers), re-rank all 1,075 players.

Key detail: the raw "accolades" direction is mostly fame (cosine 0.87 in Pythia-1.4B). So I fame-matched them: top-decile players vs. players with *equal* name recognition.

**7/**
Results across Qwen3-8B, GLM-4-9B and Muse-30B:

- random direction: nothing changes
- remove fame-matched STATS: LeBron takes #1
- remove fame-matched ACCOLADES: LeBron takes #1

Three labs, same result. Jordan's #1 rests on what the model knows about greatness. Take that away and the most-talked-about modern player wins by default.

[fig7_cross_model_ablation.png]

**8/**
Fun side effects:
- remove FAME in Muse-30B or Pythia-1.4B → Bill Russell becomes the GOAT
- remove rings in GLM → Russell (11 rings) falls #5 → #50
- strip greatness from Muse → LaMelo Ball and Giannis rise into the top 3

**9/**
Things that didn't work, for honesty:

Steering. Pushing a player's representation along a "greatness" direction makes the model like them less *in both directions*. It's damage, not a dial. (Pythia-1.4B, norm-matched random control.)

[fig5_steering.png]

**10/**
Also: the Pythia models break the pattern. In Pythia-6.9B, ablations scramble the whole ranking and LeBron collapses while Jordan survives. Could be the 2020-era training data, could be something else. I don't know yet, so I'm not claiming the result for Pythia.

**11/**
Caveats:
- concept directions are difference-of-means, not SAE features
- "production" = box-score volume, not BPM/RAPM
- raw completion prompts, no chat templates
- the probe method differs slightly between Pythia (sklearn ridge) and the rest (kernel ridge)
- I tried Inkling too, but every Inkling release that fits on one GPU is quantized in a format transformers can't load

**12/**
Next: SAE features on player tokens, and training tiny models on stats-only vs narrative-only text to see which one invents a GOAT debate.

Code, data and every figure: [link]
