# Creative Priming replication: NoveltyBench results

Generated 2026-12-24 00:08 by scripts/summarize_results.py from runs/eval/*/summary.json.

Each of our rows (**ours**) is followed by the paper's published row for the same method (*paper*, with its table and the line of paper/source/main.tex). The paper's models are Qwen3-8B, ours Qwen3-1.7B, so compare orderings and gaps between methods, not absolute values. Diversity and deviation are x 100; cells show mean ± 95% CI over the 100 prompts where the paper shows one. Metric definitions: paper section 5 and appendix (main.tex lines 432-460, 1140-1165).

## Table 1 style results

| Run | Source | Resp. Diversity | Quality | Deviation | Vendi | Distinct Clusters | Filt. Vendi | Filt. Distinct | AUC-dev Vendi | AUC-dev Dist. | AUC-qual Vendi | AUC-qual Dist. | VUS Vendi | VUS Dist. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Untrained** | |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **Direct (reference)** (Qwen3-1.7B direct (reference); n = 100) | ours | 13.4 ± 1.5 | 74.9 ± 2.3 | - | 2.31 ± 0.19 | 23.8 ± 3.0 | - | - | - | - | - | - | - | - |
| *Qwen3-8B (Reference)* | *paper, Table 1, main.tex line 495* | 12.3 ± 1.6 | 90.5 ± 1.4 | - | 2.12 ± 0.19 | 18.1 ± 3.4 | - | - | - | - | - | - | - | - |
| **CP untrained** (CP untrained; n = 100) | ours | 19.3 ± 1.7 | 79.6 ± 2.2 | 12.8 ± 1.2 | 3.15 ± 0.28 | 28.1 ± 3.1 | 1.41 ± 0.33 | 5.36 ± 1.81 | 0.604 | 3.07 | 155.2 | 611.1 | 65.0 | 349.2 |
| *CP (Untrained)* | *paper, Table 1, main.tex line 497* | 20.6 ± 1.8 | 91.7 ± 1.1 | 13.1 ± 1.3 | 3.10 ± 0.28 | 20.0 ± 3.1 | 1.48 ± 0.35 | 4.53 ± 1.67 | 0.60 | 2.31 | 182.6 | 602.6 | 69.3 | 294.9 |
| **Baselines** | |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **DGRPO, step 200** (DGRPO + deviation, step 200 (h100x4 full FT); n = 100) | ours | 14.1 ± 1.5 | 75.3 ± 2.4 | 5.6 ± 0.6 | 2.41 ± 0.20 | 24.5 ± 3.1 | 0.34 ± 0.18 | 0.69 ± 0.44 | 0.292 | 1.24 | 42.7 | 92.4 | 29.9 | 151.4 |
| *DGRPO + Deviation* | *paper, Table 1, main.tex line 505* | 34.0 ± 1.6 | 77.3 ± 2.9 | 25.6 ± 1.6 | 5.98 ± 0.47 | 33.4 ± 3.2 | 2.85 ± 0.46 | 7.59 ± 1.77 | 1.015 | 2.78 | 448.1 | 1779.4 | 168.8 | 658.0 |
| **DGRPO, step 200, second seed (seed 1)** (DGRPO + deviation, seed 1, step 200 (h100x4 full FT); n = 100) | ours | 15.1 ± 1.6 | 76.6 ± 2.3 | 6.1 ± 0.7 | 2.55 ± 0.22 | 25.8 ± 3.2 | 0.48 ± 0.22 | 1.05 ± 0.62 | 0.343 | 1.50 | 52.8 | 125.2 | 34.9 | 174.5 |
| *DGRPO + Deviation* | *paper, Table 1, main.tex line 505* | 34.0 ± 1.6 | 77.3 ± 2.9 | 25.6 ± 1.6 | 5.98 ± 0.47 | 33.4 ± 3.2 | 2.85 ± 0.46 | 7.59 ± 1.77 | 1.015 | 2.78 | 448.1 | 1779.4 | 168.8 | 658.0 |
| **DARLING, step 200 (CP data budget)** (DARLING (no deviation), step 200 (h100 full FT); n = 100) | ours | 12.5 ± 1.4 | 75.6 ± 2.2 | 4.9 ± 0.6 | 2.23 ± 0.18 | 23.1 ± 3.1 | 0.27 ± 0.16 | 0.55 ± 0.41 | 0.247 | 1.04 | 32.3 | 71.0 | 24.9 | 127.4 |
| *DARLING, 2 epochs* | *paper, Table darling-epochs, main.tex line 1987* | 13.4 ± 1.6 | 92.0 ± 1.1 | 5.1 ± 0.7 | 2.27 ± 0.20 | 19.3 ± 3.3 | 0.46 ± 0.23 | 1.20 ± 0.85 | 0.294 | 1.22 | 47.7 | 131.0 | 30.2 | 139.0 |
| **CP** | |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **CP no deviation, step 200** (CP no deviation, step 200 (h100x4 full FT); n = 100) | ours | 21.2 ± 1.5 | 78.1 ± 2.3 | 15.1 ± 1.1 | 3.43 ± 0.26 | 33.9 ± 3.1 | 2.04 ± 0.31 | 8.04 ± 2.12 | 0.733 | 4.02 | 219.7 | 960.1 | 78.1 | 472.0 |
| *CP* | *paper, Table 1, main.tex line 502* | 31.2 ± 1.6 | 88.2 ± 1.6 | 21.2 ± 1.3 | 5.39 ± 0.38 | 39.5 ± 3.3 | 4.04 ± 0.46 | 16.1 ± 2.65 | 1.404 | 6.10 | 463.6 | 2095.9 | 160.0 | 789.0 |
| **CP + deviation, step 200** (CP + deviation, step 200 (h100x4 full FT); n = 100) | ours | 22.0 ± 1.5 | 78.3 ± 2.4 | 16.3 ± 1.3 | 3.59 ± 0.28 | 35.3 ± 3.1 | 2.13 ± 0.32 | 8.71 ± 2.25 | 0.767 | 4.28 | 235.5 | 1093.1 | 83.9 | 515.2 |
| *CP + Deviation* | *paper, Table 1, main.tex line 507* | 33.4 ± 1.3 | 85.7 ± 1.9 | 25.0 ± 1.2 | 6.12 ± 0.36 | 45.3 ± 3.1 | 4.70 ± 0.43 | 22.8 ± 3.05 | 1.641 | 7.85 | 525.0 | 2885.3 | 186.5 | 1003.2 |
| **CP checkpoints** | |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **CP + deviation, step 175** (CP + deviation, step 175 (h100x4 full FT); n = 100) | ours | 21.7 ± 1.6 | 79.0 ± 2.3 | 15.8 ± 1.3 | 3.53 ± 0.29 | 33.6 ± 3.2 | 2.02 ± 0.31 | 7.85 ± 1.97 | 0.741 | 4.04 | 219.9 | 938.0 | 80.4 | 474.0 |
| *CP + Deviation* | *paper, Table 1, main.tex line 507* | 33.4 ± 1.3 | 85.7 ± 1.9 | 25.0 ± 1.2 | 6.12 ± 0.36 | 45.3 ± 3.1 | 4.70 ± 0.43 | 22.8 ± 3.05 | 1.641 | 7.85 | 525.0 | 2885.3 | 186.5 | 1003.2 |
| **CP + deviation, step 100** (CP + deviation, step 100 (h100x4 full FT); n = 100) | ours | 20.3 ± 1.6 | 79.2 ± 2.3 | 14.2 ± 1.3 | 3.30 ± 0.29 | 30.0 ± 3.1 | 1.65 ± 0.33 | 6.18 ± 1.86 | 0.667 | 3.39 | 180.8 | 736.5 | 71.7 | 395.9 |
| *CP + Deviation* | *paper, Table 1, main.tex line 507* | 33.4 ± 1.3 | 85.7 ± 1.9 | 25.0 ± 1.2 | 6.12 ± 0.36 | 45.3 ± 3.1 | 4.70 ± 0.43 | 22.8 ± 3.05 | 1.641 | 7.85 | 525.0 | 2885.3 | 186.5 | 1003.2 |

Not evaluated yet: darling_s1000 (DARLING, step 1000 (5x budget)).

## Run details

| Run | Prompts | Judge failures (scored 0) | Reference failures | Eval-judge cost | Judge | Summary written |
|---|---|---|---|---|---|---|
| cp_dev_s100 | 100 | 0/6400 | 0 | $7.61 | qwen/qwen3-235b-a22b-2507@deepinfra/fp8 | 2026-12-23 19:26 |
| cp_dev_s175 | 100 | 0/6400 | 0 | $7.36 | qwen/qwen3-235b-a22b-2507@deepinfra/fp8 | 2026-12-23 22:09 |
| cp_dev_s200 | 100 | 0/6400 | 0 | $7.83 | qwen/qwen3-235b-a22b-2507@deepinfra/fp8 | 2026-12-24 00:05 |
| cp_nodev_s200 | 100 | 0/6400 | 0 | $7.80 | qwen/qwen3-235b-a22b-2507@deepinfra/fp8 | 2026-12-24 00:02 |
| cp_untrained | 100 | 0/6400 | 0 | $7.24 | qwen/qwen3-235b-a22b-2507@deepinfra/fp8 | 2026-12-23 18:53 |
| darling_s200 | 100 | 0/6400 | 0 | $7.49 | qwen/qwen3-235b-a22b-2507@deepinfra/fp8 | 2026-12-23 18:38 |
| dgrpo_s200 | 100 | 0/6400 | 0 | $8.12 | qwen/qwen3-235b-a22b-2507@deepinfra/fp8 | 2026-12-23 18:19 |
| dgrpo_seed1_s200 | 100 | 0/6400 | 0 | $7.14 | qwen/qwen3-235b-a22b-2507@deepinfra/fp8 | 2026-12-23 21:32 |
| direct | 100 | 0/6400 | 0 | $6.16 | qwen/qwen3-235b-a22b-2507@deepinfra/fp8 | 2026-12-23 15:12 |

## Headline check (the paper's claim: CP leads the compound metrics)

- No deviation: fewer than two trained methods of this block are evaluated yet.
- With deviation, CP vs DGRPO (paper lines 507, 505): the best method is the paper's on 8 of 8 compound metrics. Best per metric: filtered_vendi CP; filtered_distinct CP; auc_dev_vendi CP; auc_dev_distinct CP; auc_qual_vendi CP; auc_qual_distinct CP; vus_vendi CP; vus_distinct CP.

## Deviations from the paper

Every number above comes from a smaller and cheaper setup than the paper's. The main differences:

- **Model size:** Qwen3-1.7B primer and response models; the paper uses Qwen3-8B for both (first planned for a 48 GB Mac, kept on the GPUs for the budget). The reward model (Skywork-Reward-V2-Llama-3.1-8B), training embedder, graders and eval scorers are the paper's.
- **Full fine-tuning (the paper does not say):** every trained model in this table (CP, DGRPO, DARLING) is fully fine-tuned on H100 GPUs at the paper's lr 1e-6: fp32 master weights, bf16 mixed precision (autocast). The paper does not state full fine-tuning vs LoRA; full fine-tuning is our assumption. A separate LoRA run on the Mac (r 64, lr 1e-5) is not in this table.
- **Batch B = 8 prompts per step instead of 256:** 8 prompts x 8 primers x 8 responses per step, 200 steps (about 1,600 training prompts, each seen once) against the paper's 2 epochs over 21,075 prompts (about 165 updates). DARLING: 1000 steps (5x, as the paper's 10 vs 2 epochs). The per-step learning signal is about 5.7x noisier.
- **Eval serving of trained models:** the fp32 exports are served by vLLM in bf16, like the base model. Checked on DGRPO step 200 (lambda_manual/checks/bf16_behaviour.py, 32 of its own answers, 10,025 tokens): the bf16 model matches the training-time forward pass (fp32 weights under bf16 autocast) at KL 0.001 nats/token with 99.1% of top-1 tokens equal, so the eval measures the policy that training sampled from and optimised. About 90% of the fp32 weight update is below bf16 resolution (checks/bf16_survival.py) and never reached that forward pass; the same weights run in pure fp32 would be a different policy (KL 0.15 from the bf16 one) that training never sampled.
- **Graders:** the paper's Llama-3.3-70B (training) and Qwen3-235B-A22B-2507 (eval) through OpenRouter, each pinned to one DeepInfra fp8 endpoint (G21): greedy but not bit-repeatable.
- **Training data:** owner rules: prompts flagged by the minors check (G22) or refused by the grader are swapped out; adult content is not filtered (as in the paper).

Gaps the paper leaves open whose choice matters most (sensitivity "high" in gaps/GAPS.md):

- **G3 delta:** 1e-12 inside the root, population variance, float64
- **G6 optimizer and precision:** AdamW (0.9, 0.999, 1e-8), wd 0.01, constant lr, no warmup, clip 1.0, fp32 master weights + bf16 autocast
- **G10 primer judge (train):** greedy, 4096, 2 retries at T 0.7, then 0; masking only as a pilot fallback
- **G17 scale-down:** B 8, lr 1e-6 constant, 200 steps; lr decision by a fixed probe set (changed)
- **G20a hidden top-k / min-p:** off in every sampling call, passed explicitly
- **G20d full FT memory:** fp32 full FT, pilot-measured savings in order, LoRA r64 fallback

Every other choice is in gaps/GAPS.md and gaps/chosen_config.json.
