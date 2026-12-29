# Creative Priming replication: results

All numbers: NoveltyBench, 100 prompts, 64 answers per prompt. Quality in sections 1 and 2 is the code default (mean of all judge components; see section 4). Scored with the paper's eval judge (Qwen3-235B-A22B-Instruct-2507, via OpenRouter, pinned to one fp8 endpoint) and the paper's metrics (see [RECIPE.md](RECIPE.md)). Mean ± 95% CI over prompts. Per-arm outputs are in `data/`.

## 1. Trained runs (Qwen3-1.7B primer and answers)

Full table with every metric, next to the paper's rows: [RESULTS_trained.md](RESULTS_trained.md).

| Arm | Quality | Filtered Vendi | Filtered distinct | Paper's row (Qwen3-8B), filtered Vendi |
|---|---|---|---|---|
| plain answers (reference) | 74.9 ± 2.3 | - | - | - |
| untrained primer (1.7B writes each primer alone) | 79.6 ± 2.2 | 1.41 ± 0.33 | 5.36 ± 1.81 | 1.48 |
| CP + deviation, trained, step 200 | 78.3 ± 2.4 | 2.13 ± 0.32 | 8.71 ± 2.25 | 4.70 |
| CP without deviation, trained, step 200 | 78.1 ± 2.3 | 2.04 ± 0.31 | 8.04 ± 2.12 | 4.04 |
| DGRPO + deviation, step 200 | 75.3 ± 2.4 | 0.34 ± 0.18 | 0.69 ± 0.44 | 2.85 |
| DARLING, step 200 | 75.6 ± 2.2 | 0.27 ± 0.16 | 0.55 ± 0.41 | 0.46 (2 epochs) |

- The paper's ordering holds: CP + deviation beats DGRPO + deviation on all 8 compound metrics. A second DGRPO seed agrees (filtered Vendi 0.48).
- Absolute values are far below the paper's. That is expected from 1.7B models and about 1,600 training prompts (the paper uses 2 passes over 21,075 with batch 256; ours used batch 8). Every departure from the paper is listed in [RESULTS_trained.md](RESULTS_trained.md) and [gaps/GAPS.md](gaps/GAPS.md).
- Paired against the untrained primer, training helps: filtered Vendi +0.72 ± 0.19, higher on 64 of 100 prompts.

## 2. Primers written without training (1.7B answers)

| Arm | Quality | Filtered Vendi | Filtered distinct |
|---|---|---|---|
| Claude Haiku 5.5 writes each primer alone (64 calls) | 82.4 ± 1.9 | 1.72 ± 0.39 | 6.65 ± 2.2 |
| the untrained 1.7B writes its own 64 primers as one set (rounds of 16, each seeing the earlier ones) | 75.0 ± 2.5 | 2.31 ± 0.38 | 7.72 ± 2.0 |
| Claude Haiku 5.5 writes all 64 primers as one set | 79.1 ± 2.0 | 3.73 ± 0.50 | 15.6 ± 3.0 |
| Claude Haiku 5.5 plans 96 directions; keep the 64 most varied (see note) | 74.1 ± 2.3 | 4.38 ± 0.52 | 16.3 ± 2.6 |
| verbalized sampling (no primers; 8 calls each listing 8 answers) | 53.8 ± 3.4 | 1.72 ± 0.41 | 3.99 ± 1.2 |

Paired per-prompt differences (mean ± 95% CI):

| Comparison | Filtered Vendi | Quality |
|---|---|---|
| 1.7B self-set minus trained CP + deviation | +0.18 ± 0.25 (not significant) | -3.3 ± 1.4 |
| Haiku set minus Haiku independent | +2.00 ± 0.32 (higher on 83/100) | -3.3 ± 1.2 |

**How the Haiku primers were written.** Through the Claude Code command line (`claude -p`). The `info.json` files record a plain system prompt, but the tool adds its own context. A few primers show this: they mention the machine they were written on ("a Mac mini", "macOS"), 3 lines in `independent`, 2 in `set64` and 1 in `plan`. Treat these arms as written by Claude Haiku inside Claude Code, not by the bare model.

Reading: a stronger writer alone does little; writing the primers **as a set** does most of the work. The Haiku set beats our trained primer model (raw Vendi higher on 94 of 100 prompts). With no training, the small model's own set shows no significant difference from our trained primer on filtered Vendi (+0.18 ± 0.25). That is not shown to be equivalent.

**Note on the "plan" arm.** It keeps 64 of 96 primers by primer variety, measured with the evaluation's own embedding model (jina-embeddings-v5-text-small). Only primers are used in that choice, never answers or grades. But a selection step that uses the evaluator's embedder favours this arm, so its numbers are not headline numbers. The clean untrained number is the set of 64 (3.73).

## 3. The like-for-like test on the paper's answer model (Qwen3-8B)

The plan primers above, answered by Qwen3-8B (the paper's answer model), 100 prompts x 64. The 8B answers were generated on a Mac with mlx_lm; the 1.7B runs used vLLM. A 17-prompt check on the 1.7B model found both backends give the same raw Vendi (+0.010 ± 0.116; data in `data/qwen3-1.7b/control_trained_primer_mlx_backend/`). The plan set was chosen by the pre-registered rule (higher 1.7B filtered Vendi), on the same 100 prompts. So this is a selected transfer comparison, not a clean held-out test, and its ratios below are biased in its favour. Before scoring, we fixed bands for filtered Vendi in lab notes that are not published: beats (lower bound above 4.70), matches (4.70 inside the CI), between (mean 4.04 to 4.70), or training wins (mean below 4.04).

| Metric | Untrained plan set + Qwen3-8B, universal-only quality (primary) | Same, all-component quality (as in `summary.json`) | Paper, trained CP + deviation | Ratio (primary) |
|---|---|---|---|---|
| quality | 88.4 ± 1.2 | 80.5 ± 2.0 | 85.7 | higher |
| deviation | 17.7 ± 1.3 | 17.7 ± 1.3 | 25.0 | 71% |
| Vendi | 5.03 ± 0.43 | 5.03 ± 0.43 | 6.12 | 82% |
| filtered Vendi | 3.69 ± 0.47 | 3.75 ± 0.48 | 4.70 | 79% |
| filtered distinct | 11.5 ± 2.2 | 11.9 ± 2.2 | 22.8 | 50% |

The `summary.json` files in `data/` use the code's default quality: the mean of all judge components. The primary column re-scores the same judge calls with only the six universal components (section 4 explains why). `judge.jsonl.gz` keeps every component, so both columns can be recomputed.

- **Verdict: training wins.** The mean is below 4.04 under both quality formulas, even with the selection step that favours the untrained arm.
- Calibration: our plain Qwen3-8B answers score quality 89.9 ± 1.5 (universal-only; 82.7 all-component) against the paper's 90.5 ± 1.4.
- The untrained set costs less quality (-1.5 against the plain 8B answers; the paper's trained primer costs -4.8), but it does not move answers as far from the default (deviation 71%). Deviation is what the paper's training reward targets. We did not test that training is what closes the gap: the primer writers also differ (Claude Haiku vs the paper's trained Qwen3-8B).

**Why the 1.7B result looked better than it was.** The same plan set reached 93% of the paper's filtered Vendi with 1.7B answers, and 80% with 8B answers. Both use the all-component quality in `summary.json`; the 79% in the table above uses universal-only quality. Two things changed at once. The 8B answers spread less under the same primers: raw Vendi fell from 6.41 to 5.03. And the filter moved, because it keeps answers that beat the answer model's own plain answers on quality, and that are far enough from them. The filter's reference changes with the answer model, so filtered metrics are not comparable across answer models. We did not separate how much of the drop each cause explains.

## 4. One unstated detail in the paper

The eval judge returns several scores per answer: six universal ones and one prompt-specific one. The paper's direct-answer quality (90.5 ± 1.4) is reproduced by the mean of the six universal scores (ours: 89.9 ± 1.5). Including the prompt-specific score gives 82.7. The paper does not say which it uses. Section 3 uses the universal-only mean; with all components, filtered Vendi is 3.75 ± 0.48, and the verdict is the same.

## Data layout

`data/qwen3-1.7b/<arm>/` and `data/qwen3-8b/<arm>/` each hold:
- `summary.json`: all metrics;
- `metrics_per_prompt.jsonl`;
- `generations.jsonl.gz`: every primer and answer;
- `judge.jsonl.gz`: every judge call;
- `clusters.jsonl`;
- `eval_args.json`.

`data/primers_untrained/` holds the Haiku-written and self-written primer sets, and the prompts that wrote them.
