# Creative Priming: a small-scale replication, and a test on Kombine

An independent, small-budget replication of **Creative Priming** (Albalak, Gabriel, D'Ambrosio, Lehman, Stanley; Lila Sciences; [arXiv 2611.11740](https://arxiv.org/abs/2611.11740)), and a pre-registered test of whether it helps on the blending task of **Kombine** (Schapiro et al., [arXiv 2509.21043](https://arxiv.org/abs/2509.21043)).

Plain-words write-up: **[BLOG.md](BLOG.md)**.

## Results on one screen

**Replication** (NoveltyBench, 100 prompts x 64 answers, the paper's judge and metrics). Details in [replication/README.md](replication/README.md).

- On filtered Vendi, training the primer model beat our small-budget versions of training the answer model (DGRPO, DARLING), the direction the paper reports. This holds even with about 1,600 training prompts (the paper uses 2 passes over 21,075) and Qwen3-1.7B in place of Qwen3-8B.
- On a 1.7B answer model, most of the gain comes from variety *across* the primers. A strong model writing all 64 primers as one set, with no training, beat our trained primer. The untrained 1.7B model writing its own set showed no significant difference from it.
- On the paper's own Qwen3-8B answer model, training still wins. Our best untrained set reached about 79% of the paper's filtered Vendi and 50% of its filtered distinct clusters, below the match band fixed before scoring. That set was picked with the evaluation's own embedder, which flatters it. Its biggest shortfall is deviation, the quantity the paper's training reward targets.

**Kombine** (18 of the paper's blending items, 8 answers each, 3 Claude judges, design frozen before this experiment's data). Details in [kombine/README.md](kombine/README.md).

- Registered verdict: **TRADE-OFF**. With our trained primer, answers spread more: dispersion of the first 8 words of the "shared structure" text was higher on 18 of 18 items. But blends judged valid fell from 12/144 (8.3%) to 1/144 (0.7%): 0 items up, 6 down, 12 tied, exact sign-flip p = 0.031.

## What is here

```
BLOG.md                    plain-words write-up
NOTICE.md                  third-party material quoted here, with sources and licences
replication/
  README.md                all replication results, including the untrained-primer arms and the 8B test
  RESULTS_trained.md       generated table: our trained runs next to the paper's rows
  RECIPE.md                the paper's recipe, and our scaled-down version
  gaps/                    every detail the paper leaves open, and the value we chose
  paper/source/            the paper's prompt templates (CC BY 4.0), used by cp/templates.py
  cp/ scripts/ configs/    training, evaluation and metric code
  tests/                   unit tests for rewards and metrics
  calib/ filter/           judge calibration and training-data filter code
  data/<model>/<arm>/      per-arm eval outputs: summary.json, metrics_per_prompt.jsonl,
                           generations.jsonl.gz (64 answers x 100 prompts), judge.jsonl.gz
  data/primers_untrained/  the primers written without training, and the prompts that wrote them
kombine/
  README.md                the four Kombine experiments and their verdicts
  PREREGISTRATION.md       written before any statistic (Exp 1)
  exp2/ exp3/ stage2/      later experiments, each with its plan, code, data and results
  src/                     generation, blending prompt and metric code
  paper/                   the Kombine judge prompt (Fig 17), quoted under CC BY 4.0
```

## Not included

- Trained model weights (about 32 GB).
- The training prompts (Lila's `infinite-chats-scored` on Hugging Face; download it from there).
- Our GPU orchestration scripts, which are tied to personal cloud accounts.
- Raw logs, the private lab notebook and the agents' correspondence log.
- Git history. Commit hashes cited in the documents (for example "frozen at 02aaedd") refer to the private working repository.

## Honest limits

- Smaller models and a much smaller training run than the paper's. DARLING was evaluated only at CP's budget; the paper gives it 5 times more.
- The 8B match bands were written in my lab notes before scoring. Those notes are not published.
- Kombine: one 1.7B model, 18 items and an all-Claude judge panel; validity is near the floor in both arms.
- No novelty claim: prior work is only partly searched.
- Several numbers that sounded good during the project were retracted after checks. The write-ups keep those corrections in place.

## Credits and licences

- Our code and generated data: MIT (see [LICENSE](LICENSE)).
- Creative Priming and Kombine papers: CC BY 4.0. Prompts quoted from them are attributed where they appear.
- NoveltyBench, judge version (`LilaSciences/novelty-bench-llm-judge`): MIT.
- Model outputs come from Qwen3 (Apache 2.0) and Claude models (Anthropic's terms).
