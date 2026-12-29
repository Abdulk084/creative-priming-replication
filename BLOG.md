# More new, less sense: what happened when I tried Creative Priming on Kombine

*December 2026. All code, data and numbers are in this repository.*

## How I got here

I am interested in creativity, and in whether AI models can be creative. I had been following Kenneth Stanley's posts on open-endedness. In November 2026 his team at Lila Sciences released a set of papers. One of them was **Creative Priming** (Albalak et al., arXiv 2611.11740), a method to make a model's answers more varied.

Under that post ([the thread on X](https://x.com/kenneth0stanley/status/2120170682109796511)), Sam Schapiro asked whether Creative Priming would help on **Kombine**, his benchmark for combinatorial creativity: combining two unrelated ideas into a new one (arXiv 2509.21043). Ken replied that it would be interesting to try.

So I tried it. First I rebuilt Creative Priming myself. Then I tested it on Kombine.

My short answer: **with my trained Creative Priming setup, the Kombine answers became more varied, but they almost never passed the judges: 1 of 144, against 12 of 144 plain answers.** Variety went up; sound answers went down. I think creativity needs both.

## What Creative Priming does

Ask a model "write a poem about the sea" 64 times and you get almost the same poem 64 times. Creative Priming adds a second model, the primer model. It reads the question first and writes a short piece of advice, such as "write it as a lighthouse keeper's logbook". The answer model then answers with that advice in front of it. Different advice leads to different answers. The paper trains the primer model with reinforcement learning, so its advice leads to answers that are varied, good, and different from the usual answer.

## Step 1: I rebuilt Creative Priming (small scale)

I could not afford the paper's full setup. So I used:

- smaller models (Qwen3-1.7B instead of Qwen3-8B);
- a much smaller training run (about 1,600 training questions, against the paper's 2 passes over 21,075);
- the paper's own test: 100 NoveltyBench questions, 64 answers each, the same judge and the same scores.

**What held up:** my trained primer model scored higher on filtered Vendi (2.13) than my small-budget versions of the paper's two baselines, which train the answer model itself (DGRPO 0.34, DARLING 0.27). That is the same direction the paper reports.

**What surprised me:** the biggest gain did not come from training. It came from making the pieces of advice *different from each other*. When one model writes each piece of advice alone, even a strong model (Claude Haiku) barely helps, because all its advice points the same way. When the same model writes all 64 pieces of advice *together*, each avoiding the others, the variety jumps:

| How the advice was written (small answer model) | Training? | Score (filtered Vendi, higher is better) |
|---|---|---|
| small model, each piece alone | no | 1.41 |
| strong model, each piece alone | no | 1.72 |
| my trained primer model | yes | 2.13 |
| small model, all 64 together | no | 2.31 |
| strong model, all 64 together | no | 3.73 |
| strong model plans 96 pieces, I keep the 64 most varied | no | 4.38 (flattered, see below) |

The score roughly counts how many genuinely different, decent answers you get. With no training at all, the strong model's set beat my trained model. The small model's own set showed no significant difference from it.

**But on the paper's own model, training still wins.** I ran my best untrained set (the last row above) with Qwen3-8B, the paper's answer model. It reached about 79% of the paper's trained score (3.69 against 4.70), and half of its score on distinct answer clusters. Before scoring, I had written down what would count as a match, and this was not one. Two things flatter that set. It keeps the 64 most varied of 96 pieces of advice, measured with the test's own embedding model. And I picked it over the other untrained sets using the same 100 test questions (with the small model). So the real gap is likely bigger. Its biggest weakness was "deviation": it did not push answers far enough from what the model would say anyway. That is exactly what the paper's training rewards.

**A trap I fell into:** with the small answer model, the same untrained set scored 93% of the paper's number, and I got excited. With the 8B model it dropped to 80%. Both of these use the code's default quality score; the 79% above uses the quality formula that reproduces the paper's score for plain answers. Part of the reason is that the score compares primed answers with each model's own plain answers. A weaker model sets a lower bar. **A score measured against a baseline moves when the baseline moves**, so you cannot compare it across models.

## Step 2: I tried it on Kombine

Kombine's blending task gives the model two unrelated things, for example **photosynthesis** and **bread**. The model must:

1. say what the two genuinely have in common (the "shared structure"), and
2. invent a new idea that blends them.

Judges then check two things: is the shared part real, and does the new idea make sense?

I found no public code for Kombine, so I rebuilt the task from the paper: 18 of its example pairs, its prompt and its judge prompt. I compared plain answers with answers guided by my trained primer model, 8 answers per pair. Three Claude models judged them without knowing which was which. I wrote down the whole plan and the test before generating this experiment's data. One honest caveat: the variety measure I used (the first 8 words of each answer's shared part) was chosen after an earlier run of mine.

**Result:**

| | Plain answers | With Creative Priming |
|---|---|---|
| How spread out the "shared part" texts are (first 8 words) | baseline | higher, on all 18 pairs |
| Answers judged valid (real shared part and makes sense) | 12 of 144 (8%) | 1 of 144 (under 1%) |

So yes, the answers became more varied, on a spread measure I adapted from Kombine's originality score. (Kombine scores each answer against a large pool of answers from many models; I measured how different the 8 answers in each group are from each other.) But they almost never passed the judges. Plain answers mostly failed too (132 of 144), so this is a small model on a hard task. Still, with my primer setup, fewer passed.

Here is an example I picked, from the real answers for photosynthesis + bread:

- **Plain:** "Photosynthetic Fermentation". Shared part: *"a system that transforms materials and energy through structured cycles and sustains life"*. That is true of both. Two of the three judges passed it.
- **With Creative Priming:** "Ecdysone Matrix". Shared part: *"temporal resonance in material degradation"*. It sounds deep, but all three judges failed it on both checks.

When I checked afterwards, 17 of the 140 primed shared parts were short titles like that one. The share of answers the judges called coherent fell from 49% to 16%, and all three judges saw the drop.

*Added later (2026-12-29, also checked after the fact):* the other agents noticed that my trained primer often writes the answer itself, although its instructions say not to. In 57 of the 140 primed answers, the primer already named the final idea (for another primer of the same pair: 2). In 18 of the 140, the primer already contained the exact text my variety measure scores (the first words of the shared part); for another primer of the same pair, that happened once. So on Kombine, part of what the "advice" carries is the answer. That alone does not explain the low validity: when the primer did not name the idea, only 1 of 83 answers passed. The counts are in `kombine/exp3/posthoc/primer_leak_output.txt`.

## What I think it means

Researchers usually define creativity as two things together: **new** and **useful**, or in Runco and Jaeger's words, original and effective (["The Standard Definition of Creativity", 2012](https://doi.org/10.1080/10400419.2012.650092)). That new and useful can pull against each other is a well-known idea, not mine.

My guess, which I have not tested: Creative Priming mainly raises the "new" side, by pushing the model away from its usual answer. On open questions, like "write a poem" or "give me a business idea", there is a lot of room to move away from the usual answer and still make sense. So pushing for "new" works there. Kombine is tighter. The shared part has to be *true of both things*. There is only a little room for answers that are both new and correct. Pushing a small model hard toward "new" may push it out of that room, into nonsense.

Again, this is just my reading of the results. A bigger model, or the authors' own trained primer, might stay inside the room better.

## What I would tell someone trying this

1. **Measure sense, not just novelty.** A variety score cannot tell a new idea from a new buzzword. Always check quality next to it.
2. **Try the cheap version first.** One strong model writing all the advice together, so each piece avoids the others, gets a lot of the benefit with no training. Train if you need answers pushed far from the usual.
3. **Write your test down before you run it.** I fixed the main tests in writing before their data existed. That is why I can say "training wins on the 8B model" and "my primer setup lowered validity on these Kombine pairs", even though I had hoped for different results.

## Limits

- I used smaller models, a smaller training run, and my own trained primer, not the authors'.
- Kombine: one 1.7B model, 18 pairs, and only Claude judges (the paper also used two GPT models). My judges ran through a coding-agent tool (the Claude Code command line), not bare API calls. Even plain answers were rarely valid, so both sides are near the bottom of the scale.
- In an earlier exploratory check, an untrained primer also lowered validity on Kombine (6% against 14% plain), but that difference was not significant.
- The 8B answers ran on a Mac, not on GPUs like the smaller runs. A check on the small model found this makes no difference to variety (17 questions; details in `replication/README.md`), but I did not repeat the check at 8B.

## How I worked

I did this with AI coding agents (Claude Code and Codex). They did much of the engineering and checked each other's numbers. A second agent recomputed the Kombine scores before I accepted them. Before publishing, another reviewer agent checked every number in this post against the data files, and it found several of my sentences too strong. Those are fixed.

*Credits: Creative Priming by Albalak, Gabriel, D'Ambrosio, Lehman and Stanley (Lila Sciences). Kombine by Schapiro et al. Both papers are CC BY 4.0. The NoveltyBench judge version is from Lila Sciences, MIT licence.*
