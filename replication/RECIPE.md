# Creative Priming replication: recipe

Source: Albalak, Gabriel, D'Ambrosio, Lehman, Stanley, "Creative Priming:
Decoupling Process from Product to Escape the Creative Paradox", Lila Sciences, arXiv 2611.11740.
The authors' prompt templates: `paper/source/` (the paper itself is not included; read it on arXiv).

> **Read this first.** This recipe was written BEFORE the runs, as the plan. Some planned values changed. What actually ran is in [RESULTS_trained.md](RESULTS_trained.md) and [gaps/GAPS.md](gaps/GAPS.md). The main differences:
> - **delta in the std:** we ran **1e-12** (inside the square root, population variance, float64; GAPS G3), not the 1e-4 planned in section 3. The paper does not state it.
> - **Training type:** every trained model in the results (CP, DGRPO, DARLING) was **fully fine-tuned** on H100 GPUs. LoRA (r 64) configs exist in `configs/` as a fallback only; no reported result uses LoRA.
> - **Where it ran:** training and 1.7B evaluation ran on rented GPUs, with the paper's eval judge (Qwen3-235B-A22B-Instruct-2507 via OpenRouter), not the Mac-only setup in section 4. Only the Qwen3-8B answers for the untrained test were generated on the Mac (mlx_lm).

## 1. What is trained

Creative priming (CP) trains ONE model: the primer model. It reads a user prompt and writes a short
"primer" (a few sentences of prompt-specific advice on what angle to think from). The primer is pasted
into the prompt of a second, FROZEN response model, which writes the answer. Only the primer model learns.
Both start as the same base model (Qwen3-8B in the paper).

The two baselines (DGRPO, DARLING) instead train the response model itself.

Lila released no trained models (checked 2026-12-22). They released two datasets:
`LilaSciences/infinite-chats-scored` (training prompts) and `LilaSciences/novelty-bench-llm-judge` (eval).

## 2. The paper's exact recipe

| Item | Paper value |
|---|---|
| Primer model (trained) | Qwen3-8B, full fine-tune |
| Response model (frozen) | Qwen3-8B |
| Quality reward model | Skywork-Reward-V2-Llama-3.1-8B |
| Embeddings for training rewards | Qwen3-Embedding-0.6B |
| Primer judge | Llama-3.3-70B-Instruct |
| DARLING partition classifier | dogtooth/similarity-classifier-f168-hf (ModernBERT) |
| Algorithm | GRPO, clipped objective, KL penalty to reference policy |
| Groups | 8 primers per prompt; 8 responses per primer |
| Batch, lr, epochs | 256 prompts, 1e-6, 2 epochs |
| Sampling | temperature 1.0, top-p 0.9 |
| Quality gate | T = -5.0, tau = 1.0 (logistic on raw RM score) |
| Training data | Infinite-Chats prompts with LLM suitability score >= 6 of 9: 21,075 prompts |
| Primer templates | pool of 32 (only 1 published); evaluation uses the published one |
| Deviation reference | 8 responses per prompt from the initial model |
| Eval data | NoveltyBench, 100 prompts, 64 samples per prompt, temp 1.0, top-p 1.0, max 4,096 tokens |
| Eval thinking | Qwen3 thinking on, thinking text stripped before scoring |
| Eval quality judge | Qwen3-235B-A22B-Instruct-2507, prompt-specific rubric (template in `paper/source/`) |
| Eval embeddings | jinaai/jina-embeddings-v5-text-small |
| Eval clusters | yimingzhang/deberta-v3-large-generation-similarity |

### Reward (one scalar per primer, all factors in [0,1], multiplied)

Reward = C * D_intra * D_inter * J_CP * D_CP_intra * D_CP_inter

- d(a,b) = min(1, 1 - cos(phi(a), phi(b))), phi = Qwen3-Embedding-0.6B.
- C = mean over the primer's 8 responses of Dev_k * sigmoid((q_k - T)/tau).
  Dev_k = mean distance of response k to the 8 reference responses. q_k = RM score on the ORIGINAL prompt
  (no primer). No-deviation variant: C = fraction of responses with q_k > T.
- D_intra = mean pairwise distance among the primer's 8 responses.
- D_inter = mean distance from this primer's responses to the other 7 primers' responses (same prompt).
- J_CP = direct_address(0/1) * mean(specificity, thinking strategy, content focus, prompt faithfulness,
  focus)/100, from the primer judge (template `paper/source/judge_template.txt`). Failed parse -> 0.
- D_CP_intra = mean distance from this primer to the other 7 primers for the same prompt.
- D_CP_inter = mean distance from this primer to all primers of the other prompts in the batch.

Advantage: (r - mean)/sqrt(var + delta) within the 8 primers of a prompt.

### Evaluation metrics

- Quality: judge score per response (0-100). Deviation: MIN distance to 64 direct-generation responses.
- Diversity: mean pairwise distance. Vendi: exp(entropy of eigenvalues of K/n), K = 1 - d.
- Distinct clusters: greedy partition with the deberta similarity classifier (NoveltyBench method).
- Filtered Vendi / distinct: keep responses with quality > per-prompt mean quality of direct generation AND
  deviation > 0.2, then measure spread.
- AUC-dev: sweep deviation threshold 0..100 step 1, trapezoid. AUC-qual: sweep quality threshold.
  VUS: joint sweep, volume under the surface.

## 3. Gaps the paper does not state (our defaults)

| Gap | Default |
|---|---|
| Clip epsilon | 0.2 |
| KL weight beta | planned 0.04; ran 0.001 (GAPS G2) |
| delta in the std | 1e-4 (planned; **ran 1e-12**, see the note at the top) |
| Primer length, thinking for primer | max 512 tokens, thinking off |
| Thinking and length for responses during training | thinking off, max 1,024 tokens (pilot) |
| The other 31 primer templates | planned: the single published template; ran: a pool of 32, 31 written by us plus the published one, which is used at eval (GAPS G11, `gaps/primer_templates/`) |
| How eval quality combines universal and prompt-specific parts | mean over all components |
| Quality sweep range for AUC-qual and VUS | 0..100 step 1 |
| Optimizer, warmup | AdamW, no warmup |

## 4. Small-model version for this Mac (M4 Pro, 48 GB)

| Role | Paper | This Mac |
|---|---|---|
| Primer (trained) | Qwen3-8B full FT | Qwen3-1.7B, LoRA (full FT if memory allows); **ran: full FT on H100s** |
| Response (frozen) | Qwen3-8B | Qwen3-1.7B served with MLX |
| Reward model | Skywork-V2-Llama-3.1-8B | same (keeps T = -5.0 meaningful) |
| Training embeddings | Qwen3-Embedding-0.6B | same |
| Primer judge | Llama-3.3-70B | Llama-3.1-8B-Instruct 4-bit (MLX, already cached) |
| Batch | 256 prompts | 8 prompts (groups of 8 x 8 kept exact) |
| Eval judge | Qwen3-235B-A22B-Instruct-2507 | Qwen3-30B-A3B-Instruct-2507 4-bit (same family) |
| Eval embeddings, clusters | jina v5 small, deberta | same |

The code takes model names and server URLs as settings, so the same scripts run the full recipe on rented
GPUs (vLLM servers instead of MLX).

## 5. Order of work

1. Downloads (datasets, models, scorers).
2. Rewards and metrics as tested code; check each formula against the paper.
3. Baseline eval on NoveltyBench: direct generation and untrained primer (the paper's top two rows).
4. Train CP-small (with deviation), evaluate.
5. Baselines DGRPO and DARLING if time allows.
