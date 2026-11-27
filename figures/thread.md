# X thread: goat-interp

One image per tweet where marked, all in figures/. Tweets over 280 chars need X Premium.

---

**1/**
I asked 41 open-source language models who the NBA GOAT is, then opened them up to see why.

36 say Jordan. But find the "accolades" direction inside the model, delete it, and in 2 out of 3 of them LeBron takes the crown. 🧵

[fig10_sweep_flip.png]

**2/**
Setup:
- 41 models: every Qwen generation (1.5, 2, 2.5, 3, 3.5, 3.6, 3.8) from 0.5B to 35B, Mistral/Ministral, GLM-4, Meta's Muse-Glimmer-30B
- 1,075 NBA players with career stats + accolades from stats.nba.com
- GOAT score = log p(player | "The greatest basketball player of all time is")

**3/**
The vote: Jordan #1 in 36 of 41 models, LeBron #2 in almost all of them.

The only dissenters are tiny: Qwen2.5-3B and Qwen3-0.6B pick LeBron, three sub-1B models pick Kobe.

Jordan also wins 80-100% of 20 reworded versions of the question in every model I checked.

**4/**
First confound: fame. Famous players get named more, full stop.

I measured name recognition as log p(name | "An NBA player named"). In 0.5B models it explains ~90% of the GOAT score. At 27-35B, 55-70%.

Small models vote on fame. Bigger ones look at the résumé.

[fig8_sweep_fame.png]

**5/**
What does a model know about a player from the name alone?

Linear probes on the residual stream at the name token: career production goes from R² ~0.3 at 0.5B to 0.7-0.8 at 27-35B, in every family. Shuffled-label control ≈ 0.

[fig9_sweep_probe.png]

**6/**
So why Jordan? Ask them and every model says the same thing.

Prefill "...is Michael Jordan, because" and 8 of the 9 models I tested continue with some version of "six championships and five MVPs." (Pythia just says "he is the greatest player.")

That's the human argument, recited back. Is it actually what drives the pick?

**7/**
I asked Jordan vs LeBron criterion by criterion, forced choice, both answer orders averaged.

Every model gives Jordan peak, rings and fame. Most also give him Finals and clutch. Several give LeBron longevity.

They know LeBron's case. They just weigh peak over longevity.

[fig11_criteria.png]

**8/**
Causal test: build concept directions (fame-matched: top-decile players vs players with equal name recognition) and project them out of the residual stream.

Of 36 Jordan models, LeBron becomes #1 after deleting:
- accolades: 24 (67%)
- stats: 16 (44%)
- rings: 11 (31%)
- a random direction: 1 (3%)

**9/**
Where is the decision made? Direct logit attribution on "Who is the GOAT? (A)/(B)".

It settles about 50-65% of the way through the network, and in Qwen1.5, Qwen3 and GLM a small set of late attention heads carries it. Knock out the top 20 (of ~1,000) and the Jordan preference drops 60-75%. 20 random heads: nothing.

[fig12_knockout.png]

**10/**
Where does that come from? For Pythia the training data (the Pile) is public, so I counted.

LeBron is mentioned 1.5x MORE than Jordan. But Jordan appears next to "GOAT" / "greatest of all time" 1.7x more.

Pythia-1.4B follows raw mentions and picks LeBron. Pythia-6.9B weights the association ~3x more and picks Jordan.

**11/**
What didn't work:
- steering: pushing a "greatness" direction makes the model like the player less in BOTH directions. Damage, not a dial
- trying to decompose the GOAT score into criteria weights: every open-ended criterion prompt correlates 0.8-0.95 with fame, so the weights aren't identifiable
- the biggest, newest Qwens keep Jordan #1 no matter what single direction I delete

[fig5_steering.png]

**12/**
Caveats:
- concept directions are difference-of-means, not SAE features
- "production" = box-score volume, not BPM/RAPM
- raw completion prompts, no chat templates
- head attribution only validated on 5 models (hybrid linear-attention Qwens and Muse don't decompose cleanly)
- Pile counts: 13 players, suggestive only

**13/**
Next: SAE features on player tokens, and training tiny models on stats-only vs narrative-only text to see which one invents a GOAT debate.

Code, data and every figure: https://github.com/lblommesteyn/goat-interp
