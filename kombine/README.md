# Does Creative Priming help on Kombine's blending task?

**Origin.** On X (11 Nov 2026), Sam Schapiro asked Kenneth Stanley whether Creative Priming would help on Kombine. Kombine is a benchmark for combining unrelated ideas ([arXiv 2509.21043](https://arxiv.org/abs/2509.21043)). Stanley replied that it would be interesting to try. We found no released code for Kombine, so the blending task was rebuilt from the paper: 18 of its Fig 4 item pairs (item 018 is excluded as a leak item), its blending prompt (Fig 11) and its blend judge prompt (Fig 17). The prompts are quoted under CC BY 4.0.

**Setup.**
- Response model: Qwen3-1.7B (MLX, local).
- Primers: written by our trained Creative Priming model (`cp_dev_s200` from the replication) or by the untrained base model.
- Originality metric: Kombine's within-arm dispersion (M3: mean cosine distance to the 5 nearest other answers, all-MiniLM-L6-v2).
- Validity: the paper's Fig 17 judge. Validity needs a majority of three Claude judges (Haiku 4.5, one of the paper's three judges, plus Sonnet 5.5 and Opus 5.5) on both "generic space OK" and "coherent".

## Results, in order

| Experiment | Question | Verdict | Status |
|---|---|---|---|
| Exp 1 ([PREREGISTRATION.md](PREREGISTRATION.md), [RESULTS.md](RESULTS.md)) | Do primed blends spread more? | Untrained primer: EFFECT, 15+/3-, p=0.004. Trained primer: 17+/1-, but CONFOUNDED with answer length (1.44x longer) | registered |
| Exp 1 post hoc ([posthoc/](posthoc/)) | Is the trained gain only length? | Survives cutting every answer to 8 words (18+/0-) | post hoc, plan committed first |
| Exp 2 ([exp2/RESULTS.md](exp2/RESULTS.md)) | Does Fig 11's worked example limit spread? | NO DETECTABLE EFFECT on spread (12/18, p=0.12). The example drives verbatim copying (15/140 vs 0/143 copies) | registered |
| Stage 2 ([stage2/RESULTS.md](stage2/RESULTS.md)) | Are primed blends judged better? | Validity at the floor; trained-primer coherence drops (0+/16- by panel majority; clear with Sonnet and Opus, not detected with Haiku) | exploratory, not registered |
| **Exp 3** ([exp3/PROPOSAL.md](exp3/PROPOSAL.md), [exp3/RESULTS.md](exp3/RESULTS.md)) | **Does the trained package help: more spread without losing validity?** | **TRADE-OFF** | **confirmatory, frozen before its own data** |

## Exp 3, the answer

- **Spread (E2):** the dispersion of the first 8 words of each answer's generic space (its "shared structure" text) is higher with the primer on 18 of 18 items (+0.24). Prefixes are used because primed answers are longer. In post-hoc checks, the result holds when every generic space under 8 words is dropped (17+/0-), and with 5-word prefixes (17+/1-).
- **Validity (E1, intention to treat):** 12/144 plain answers were judged valid against 1/144 primed. Per item: 0 up, 6 down, 12 tied; exact sign-flip p = 0.031; 90% CI of the difference -13.9 to -2.8 points. Non-inferiority within 10 points is not shown. Harm larger than 10 points is not shown either (point estimate -7.6).
- **Why (post hoc, descriptive):**
  - Coherence fell from 48.6% to 16.0% (0+/16-), and all three judges see it.
  - **Added 2026-12-29, post hoc, descriptive.** The trained primer often writes the answer itself, although its template says not to answer. Two separate counts ([exp3/posthoc/primer_leak.py](exp3/posthoc/primer_leak.py), [output](exp3/posthoc/primer_leak_output.txt)). (a) The primer already named the concept: in 57 of the 140 parsed primed answers, the final concept name appears in that answer's own primer (case-sensitive whole-word match), against 2 of 140 in another primer for the same pair, and on all 18 pairs. (b) The primer already contained the scored text: in 18 of 140, the whole scored 8-word generic-space prefix appears verbatim in its own primer (8 full 8-word prefixes, 10 shorter), against 1 of 140 in another primer for the same pair. The concept name itself never appears in the scored prefix (0 of 140). 135 of 144 primers use the phrase "generic space". Name carry-over does not explain the validity drop on its own: 0 of the 57 in (a) were valid, and only 1 of the other 83.
  - 17 of the 140 primed "shared structures" are short buzzword titles. In a picked example, for *photosynthesis + bread*, the plain model wrote "a system that transforms materials and energy through structured cycles and sustains life"; the primed one wrote "temporal resonance in material degradation".
- Scored output: [exp3/score3_output.txt](exp3/score3_output.txt). Two sessions computed it independently and the outputs are byte-identical. This is a recompute of one dataset, not a replication. Its verdict line says "(beyond the 10-point margin)". That overstates the result: it only means the 90% interval reaches past -10 points. The frozen scorer was not edited after seeing outcomes; see [exp3/score3_output_NOTE.md](exp3/score3_output_NOTE.md).

**Scope.** One 1.7B response model, the 18 Fig 4 items (no item generalisation), an all-Claude judge panel (the paper also used two GPT models), and the full Creative Priming package (no attribution to primer text or to training). Validity is near the floor in both arms. This does not show that primed blends are worse in general.

## How the work was checked

- **Designs fixed in advance, with dated amendments.** Exp 3's design was frozen before its data existed. Exp 1 had dated amendments during its run (for example Amendment 9) and one disclosed peek (Amendment 4). The 8-word prefix measure used in Exp 3 was chosen after seeing Exp 1.
- **Hashes pinned.** Generation and judgment files were hashed and committed before any scoring.
- **A selected sample cannot score itself.** The embedder, judge or metric that selected anything never scored the result.
- **Errors left visible.** Several mistakes were found along the way, for example a verdict label that overstated a confidence interval. They are corrected in place and the corrections stay visible.
- **Timeline.** The dated log between the AI agents (reviews, pinned blind predictions, corrections) and the git history are not published. The RESULTS files summarise what they recorded. Cited commit hashes refer to the private working repository. Quotes of the owner's chat messages are redacted in this copy, marked [owner's words redacted].

## Reproduce

- Run the generation scripts from the repository root with `PYTHONPATH=replication`, because they import `cp.templates`, which lives in `replication/cp/`. Example: `PYTHONPATH=replication python kombine/exp3/gen3.py --out /tmp/gen3_rerun.jsonl`. Always pass `--out`: the default path is the released data file, and the scripts append to it. Exp 1's `src/gen.py` also requires `--items kombine/src/fig4_items.json`, and its default `--out` (`results/gen.jsonl`) is relative to the current directory, so from the repository root it writes a new file rather than appending to `kombine/results/gen.jsonl`; `exp2/gen2.py` and `exp3/gen3.py` default to their released files.
- `src/gen.py`, `exp2/gen2.py` and `exp3/gen3.py` load Qwen3-1.7B in-process with `mlx_lm` (`mlx-community/Qwen3-1.7B-bf16`; Apple silicon). `src/gen.py` and `exp3/gen3.py` also need the trained primer weights, which are not in this repository: the scripts look for them at `models_lambda/cp_dev_s200/` under the repository root (a Qwen3-1.7B checkpoint, CP + deviation, step 200); `exp2/gen2.py` uses no primer. The scripts are published exactly as they ran.
- Exp 3 rows carry their SHA-256 seeds. Exp 1 seeds came from Python's `hash()`, so Exp 1 is not seed-reproducible.
- To re-score Exp 3, run `python -I score3.py --k 8` from `exp3/`. It needs `numpy` and `sentence-transformers`, and it reproduces `score3_output.txt`.
