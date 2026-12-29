# Gap decisions for the Creative Priming replication (final)

Paper: Albalak et al., "Creative Priming", arXiv 2611.11740. 

Our scale: Qwen3-1.7B primer (full fine-tune, fp32 master weights), frozen Qwen3-1.7B response model,
Skywork-Reward-V2-Llama-3.1-8B, Qwen3-Embedding-0.6B, G_CP = 8 primers per prompt, G_resp = 8 responses per
primer, B = 8 prompts per optimizer step, 200 optimizer steps (the paper's run is about 165 steps).

How to read this file. Each gap has: the final choice, why, evidence, confidence, sensitivity (how much the
results depend on it), the main alternative, and what the two reviews (fidelity and training dynamics) did to
it. "Paper NNN" means line NNN of `paper/source/main.tex`. "Sources" means files under `gaps/sources/`. The
machine-readable version is `gaps/chosen_config.json`; settings the code cannot express yet are in its
`not_yet_supported` list.

## Summary table

| Gap | Final choice | Conf. | Sens. |
|---|---|---|---|
| G1 clip epsilon | symmetric 0.2, no clip-higher | high | low |
| G2 KL | beta 0.001, per-token k3 in the loss, frozen initial model as reference | medium | low |
| G3 delta | 1e-12 inside the root, population variance, float64 | medium | high |
| G4 updates per batch | one optimizer step per batch, fully on-policy | high | low |
| G5 loss aggregation | `dr_grpo`, our code computes the paper advantage, TRL scaling off | medium | low |
| G6 optimizer and precision | AdamW (0.9, 0.999, 1e-8), wd 0.01, constant lr, no warmup, clip 1.0, fp32 master weights + bf16 autocast | medium | high |
| G7 primer generation (train) | thinking off, max 512, T 1.0, top-p 0.9, top-k off, keep truncated | low | medium |
| G8 response generation (train) | thinking off, max 1024, T 1.0, top-p 0.9, top-k/min-p off | low | medium |
| G9 reference responses | 8 plain-prompt answers from the initial responder, G8 settings, frozen | high | medium |
| G10 primer judge (train) | greedy, 4096, 2 retries at T 0.7, then 0; masking only as a pilot fallback | medium | high |
| G11 template pool | one random template per prompt visit, shared by its 8 primers; template_01 at eval | medium | medium |
| G12 eval quality | equal-weight mean of 6 universal + k specific scores | low | medium |
| G13 sweeps and AUC units | dev 0..1 step 0.01; quality 0..100 step 1 at dev 0.2; VUS 101x101; empty = 0 | high | low |
| G14 eval length | 4096 covers thinking + answer; unclosed thinking = empty answer | medium | low |
| G15 RM input | Skywork card format, original prompt, think span stripped | high | medium |
| G16 embeddings | Qwen3-Embedding plain encode; jina v5 text-matching at eval | medium | low |
| G17 scale-down | B 8, lr 1e-6 constant, 200 steps; lr decision by a fixed probe set (changed) | medium | high |
| G18 baselines | DGRPO = CP settings; DARLING own recipe, 1000 steps, also scored at 200 | medium | medium |
| G19 seeds | one seed, one n = 64 eval per method, CI over prompts | medium | low |
| G20a hidden top-k / min-p | off in every sampling call, passed explicitly | high | high |
| G20b primer sampling (eval) | T 1.0, top-p 1.0, top-k off, thinking off, max 512 | low | medium |
| G20c KL gradient form | TRL ratio-corrected k3 | medium | low |
| G20d full FT memory | fp32 full FT, pilot-measured savings in order, LoRA r64 fallback | medium | high |
| G20e prompt text and filter | first user turn, score >= 6 and well-formed (21,075) | high | low |
| G20f thresholds | strict ">" everywhere | medium | low |
| G20g filtered distinct | one partition of all 64, count survivor labels | low | low |
| G20h eval judge failures | greedy, 4096, 2 retries; still failing = quality 0 (changed) | low | low |
| G20i DARLING quality | raw Skywork score incl. negatives, no std normalisation | medium | medium |
| G20j API transfer | T 1.0, provider defaults, max 4096 | low | low |
| G20k checkpoints | final checkpoint; resumable save every 10 steps, keep 1; bf16 exports at 100/175/200 (changed) | medium | low |
| G20l zero-variance groups | keep (A = 0), log the fraction | high | low |
| G20m train/eval overlap | check and drop matches, report the count | medium | low |
| G20n system prompt | none for any model | high | low |
| G20o ratio level | token level | high | low |
| G20p `delta` name clash | advantage delta only; TRL's `delta` stays None; assert it | high | medium |
| G20q long prompts | no length filter; log lengths; drop > 2048 tokens only on OOM | medium | low |
| G21 remote graders | the paper's two grader models on OpenRouter, each pinned to one DeepInfra fp8 endpoint, fallbacks off; greedy but not bit-repeatable (owner decision) | high | medium |
| G22 minors check | each prompt classified by the training grader before its step; YES -> discard and swap for a pool prompt; withheld if no pool prompt is left (owner rule) | high | low |

Changed by a reviewer: G17 and G20k (training-dynamics review), G20h (fidelity review). Small additions
(logging, fallbacks, asserts) were also taken into G2, G3, G10, G18, G20d, G20i and G20p. No challenge was
rejected outright; the only conflict (G20h) was settled by the paper-evidence rule.

> **ATTENTION:** two things only you can decide before the full-FT run: whether to raise Metal's per-process
> wired-memory limit (G20d), and keeping at least 55 GB of disk free (G20k; 56 GiB is free today).

> Owner decision (2026-12-22): raising the wired-memory limit and LoRA are both allowed. Order: full fine-tune within the default limit; if it does not fit, raise the limit to 40,960 MB (owner runs the sudo command) and retry; LoRA (r 64, alpha 128, lr 1e-5) only if it still does not fit, reported as a deviation.

---

## G1. Clip epsilon

- **Final:** symmetric clip 0.2, no clip-higher. `epsilon 0.2`.
- **Why:** The paper writes clip(rho, 1-eps, 1+eps) with one eps, and resets pi_old to pi after each single
  update, so rho = 1 at the update and the clip never binds. 0.2 is the default in verl, TRL, OpenRLHF, DARLING.
- **Evidence:** Paper 867, 879-891, 900-901, 944-954, 963-964. Sources `verl_upstream_actor.yaml`,
  `trl_grpoconfig_defaults_by_version.txt`, `darling_hyperparameters_extract.txt`.
- **Confidence:** high. **Sensitivity:** low (no effect while there is one update per batch).
- **Alternative:** DAPO clip-higher (0.2 / 0.28); only matters with batch reuse.
- **Reviews:** both agreed. Unchanged.

## G2. KL weight, estimator, reference

- **Final:** beta 0.001, per-token k3, KL as a loss term, reference = frozen initial Qwen3-1.7B. `beta 0.001`
  (code default 0.04 must change). TRL keeps the reference fixed (`sync_ref_model=False`). With LoRA the reference
  is the model with the adapter turned off.
- **Why:** The paper puts beta * KL(pi || pi_ref) in the loss, as verl's `use_kl_loss` does. The paper reran
  DARLING on its own verl recipe (`kl_loss_coef 0.001`, `low_var_kl`), so the same stack most likely used 0.001 for
  CP. At lr 1e-6 for about 200 steps the KL term is about 1e-4 of the policy term.
- **Evidence:** Paper 271, 424, 893-898, 917, 956-961. Sources `darling_repo_verl_wildchat_scripts_darling.sh`,
  `verl_upstream_actor.yaml`, `deepseekmath_arxiv_2402.03300.txt`.
- **Confidence:** medium. **Sensitivity:** low.
- **Alternative:** 0.04 (DeepSeekMath, old TRL); 0.0 (TRL 1.20 default), the accepted memory fallback (G20d),
  recorded as a deviation if used.
- **Reviews:** both agreed. Dynamics review added "watch mean KL per step"; TRL already logs `kl` to
  `trainer_log.jsonl`, so nothing new is needed.

## G3. delta in (r - mu) / sqrt(var + delta)

- **Final:** delta 1e-12 inside the root, population variance (divide by G), float64. `delta 1e-12` (code default
  1e-4 must change), `advantage paper`.
- **Why:** The reward is a product of six [0, 1] factors, so it is tiny. Smoke-run group std was 1.5e-4 to 1.2e-3.
  With delta 1e-4, sqrt(delta) = 0.01 swamps that and shrank advantages to std 0.02 instead of about 1. 1e-8 is
  still as large as the variance. 1e-12 gives 1e-6 on the std scale, like verl's std + 1e-6. A wrong delta breaks
  per-group equalisation, makes KL 10-70x heavier, and with `dr_grpo`'s /512 pushes gradients towards Adam's eps.
- **Evidence:** Paper 206, 270, 875, 938, 1014. `runs/smoke/train/reward_log.jsonl`. Source
  `cp_paper_numeric_checks.txt` item 3.
- **Confidence:** medium. **Sensitivity:** high.
- **Alternative:** TRL form std_unbiased + 1e-4; verl form std_unbiased + 1e-6.
- **Pilot check:** `reward_group_std` and `advantage` std are already in `reward_log.jsonl`. If group std is ever
  below 1e-6, revisit.
- **Reviews:** both agreed. Unchanged.

## G4. Updates per batch

- **Final:** one optimizer step per generated batch, fully on-policy. `num_iterations=1`,
  `steps_per_generation = gradient_accumulation_steps` (hard-coded). With 8 prompts x 8 primers and micro batch 8,
  that is 8 accumulation steps per update.
- **Why:** The algorithm boxes have no inner loop and set pi_old to pi after each update; DARLING and verl default
  to one epoch per batch.
- **Evidence:** Paper 869-902, 924-965. `scripts/train_cp.py` header.
- **Confidence:** high. **Sensitivity:** low.
- **Alternative:** reuse each batch 2-4 times (not in the paper).
- **Reviews:** both agreed. Unchanged.

## G5. Loss aggregation

- **Final:** sum of token terms per primer, mean over primers, constant divisor. `loss_type dr_grpo`,
  `advantage paper` (gives TRL `scale_rewards="none"`). Never `grpo`.
- **Why:** The paper's objective has no length normalisation; on-policy its gradient is mean_i A_i sum_t grad
  log pi. `dr_grpo` matches up to a constant that Adam removes. verl token-mean differs only by one scalar per step.
  TRL `grpo` divides each primer by its own length, which changes the direction.
- **Evidence:** Paper 879-891, 942-954. Source `trl_1.20.0_grpo_excerpts.txt`.
- **Confidence:** medium. **Sensitivity:** low (vs `dapo`); medium if `grpo` were used.
- **Alternative:** `dapo` (token mean, closest to verl default).
- **Reviews:** both agreed. The dynamics review estimated per-parameter gradient RMS around 1e-6, well above Adam
  eps, once G3 is fixed. Unchanged.

## G6. Optimizer, schedule, clipping, precision

- **Final:** AdamW (0.9, 0.999, eps 1e-8), weight decay 0.01, constant lr, no warmup, grad-norm clip 1.0. Full
  fine-tune with fp32 master weights and fp32 Adam states, bf16 autocast, gradient checkpointing.
  `lr_scheduler_type constant`, `weight_decay 0.01`, `max_grad_norm 1.0`, `no_lora`, `dtype float32`,
  `bf16_mixed_precision`, `gradient_checkpointing`. TRL optimizer `adamw_torch_fused`; check it runs on MPS.
- **Why:** The paper gives only lr, batch and epochs; verl/DARLING defaults are the closest lineage. We measured
  that a 1e-6 step on bf16-stored weights changes only 1.2-1.4% of them, so fp32 master weights are required.
  Constant lr avoids TRL's linear decay, which would halve total movement in a short run.
- **Evidence:** Paper 423. Sources `verl_upstream_optim_fsdp.yaml`, `darling_repo_verl_ppo_trainer.yaml`,
  `check_bf16_rounding.txt`.
- **Confidence:** medium (high for fp32 master weights). **Sensitivity:** high (precision); low (betas, wd).
- **Alternative:** weight decay 0.0; cosine with 3% warmup (OpenRLHF).
- **Reviews:** both agreed. Unchanged.

## G7. Primer generation in training

- **Final:** thinking off, max 512 new tokens, stop at EOS, T 1.0, top-p 0.9, top-k off. Truncated primers stay in
  the loss; truncation rate is logged. `primer_thinking false`, `primer_max_tokens 512`, `primer_temperature 1.0`,
  `primer_top_p 0.9`, `top_k=0` (hard-coded), TRL `mask_truncated_completions=False`.
- **Why:** The template asks for a few sentences. Published primers are 64-130 words with no think span; a
  commented paragraph says the primer stays separate from thinking. Our sizing run gave mean 89-111, max 180
  tokens. Thinking on would fill most loss tokens with text the reward never sees.
- **Evidence:** Paper 137, 245, 429, 581-582, 830 (comment), 1867. `runs/sizing_policy_1p7b.json`.
- **Confidence:** low. **Sensitivity:** medium.
- **Alternative:** thinking on, max about 2048, strip the think span before responder, judge and embedder.
- **Reviews:** both agreed. Dynamics review: watch primer length drift (`primer_chars` and TRL's clipped ratio are
  already logged).

## G8. Response generation in training

- **Final:** frozen responder, thinking off, max 1024, T 1.0, top-p 0.9, top-k and min-p off. Strip any think span
  before RM and embedder; score truncated answers as they are; log the truncation rate. `resp_thinking false`,
  `resp_max_tokens 1024`, `resp_temperature 1.0`, `resp_top_p 0.9`. Top-k must be sent as disabled (G20a).
- **Why:** The paper's T 1.0 / top-p 0.9 sentence covers training. The reran DARLING recipe caps responses at 1024,
  which would cut thinking traces. Our 1.7B non-thinking answers average about 280 tokens, 0/64 truncated. Thinking
  on would roughly triple the main cost (512 responses per step).
- **Known mismatch:** train with a non-thinking responder, evaluate with a thinking one (as the paper likely did).
- **Evidence:** Paper 423-424, 428-429. `runs/sizing_servers.json`.
- **Confidence:** low. **Sensitivity:** medium.
- **Alternative:** thinking on, max 2048-4096 (closer to eval, about 3x slower).
- **Reviews:** both agreed. Unchanged.

## G9. The 8 reference responses

- **Final:** 8 direct answers per training prompt from the initial responder, plain prompt with no primer, exactly
  the G8 settings, generated once and frozen. `reference_file` (default `<output_dir>/reference.jsonl`), via
  `ReferenceStore` or `scripts/make_reference.py --n 8 --temperature 1.0 --top_p 0.9 --max_tokens 1024`.
- **Why:** The paper uses eight responses per prompt from the initial checkpoint, cached. Matching settings means
  deviation rewards new content, not a settings difference.
- **Evidence:** Paper 292, 404, 921, 1008-1010.
- **Confidence:** high. **Sensitivity:** medium.
- **Alternative:** none worth taking.
- **Reviews:** both agreed. Unchanged.

## G10. Primer judge in training: decoding and parse failures

- **Final:** greedy (T 0), max 4096. On a parse failure retry up to 2 times at T 0.7; if all fail, J_CP = 0 (the
  paper's rule). Log the failure rate before and after retries. `judge_temperature 0.0`, `judge_max_tokens 4096`;
  training retries need new flags.
- **Pilot fallback (added):** if the post-retry failure rate with the chosen grader stays above about 2%, mask the
  failed primer instead (A = 0 and left out of its group's mean and std), and record this as a deviation.
- **Why:** The paper scores failures as 0, but the authors' 70B judge had 0 failures on 26,066 calls, so the rule
  almost never fired. Our small judge failed 19%. Under a multiplicative reward with tiny group std, one zeroed
  primer gets an advantage of about -2 to -3, which is pure noise if the failure is unrelated to primer quality.
- **Evidence:** Paper 352 (comment), 354-359, 1097. Source `hf_infinite_chats_scored_README.md`.
  `runs/sizing_servers.json`.
- **Confidence:** medium. **Sensitivity:** high with a weak judge; low with a strong one.
- **Alternative:** no retries (literal); the judge's own sampling defaults.
- **Reviews:** fidelity agreed. Dynamics agreed and proposed the masking fallback. **Accepted** as a pilot-gated
  fallback only: the default stays 0 because the paper states that rule, and masking is used only in the regime the
  paper never faced (frequent failures).

## G11. The 32-template pool

- **Final:** train with `gaps/primer_templates/` (01 published, 02-32 reconstructed). One template drawn uniformly
  at random per prompt visit with a fixed seed, shared by that prompt's 8 primers. Evaluate with template_01 only.
  Needs new flags (template dir, template seed).
- **Why:** The paper says one of 32 templates wraps each prompt in training and the published one is used at eval.
  Algorithm 2 conditions all G_CP primers of a prompt on one template, so the group baseline stays fair. With
  8 prompts x 200 steps each prompt is seen once, so per prompt = per visit.
- **Evidence:** Paper 403, 412, 919, 929, 2013. `gaps/primer_templates/README.md`.
- **Confidence:** medium (rule), low (that our texts resemble theirs). **Sensitivity:** medium.
- **Alternative:** published template only. Run the README's per-template check on about 10 prompts first. Report
  results as "trained with a reconstructed pool".
- **Reviews:** both agreed. Unchanged.

## G12. Eval quality aggregation

- **Final:** equal-weight mean of the 6 universal and k prompt-specific scores (0-100). Store the judge's own
  aggregate and every component. `cp/judges.py parse_eval_judge` (current).
- **Why:** Unstated. The same authors use equal-weight criterion means for J_CP. Filtered metrics use a relative
  per-prompt threshold, so they are robust to this; AUC-qual and VUS are not.
- **Evidence:** Paper 409, 439, 840 (comment). Source `hf_novelty_bench_llm_judge_README.md`.
- **Confidence:** low. **Sensitivity:** medium (AUC-qual, VUS).
- **Alternative:** 6 universal + judge aggregate; 50/50 universal vs specific.
- **Reviews:** both agreed. Unchanged.

## G13. Threshold sweeps and AUC units

- **Final:** AUC-dev: quality at the per-prompt reference mean, deviation 0..1 step 0.01, dx 0.01. AUC-qual:
  deviation fixed at 0.2, absolute quality 0..100 step 1, dx 1. VUS: 101 x 101 grid, trapezoid over deviation then
  quality. Per prompt, then mean. Empty survivor set = 0. `cp/metrics.py sweep_metrics`; keep sweeps on.
- **Why:** The caption gives the deviation sweep; table magnitudes (AUC-dev 1.641 vs filtered Vendi 4.70, AUC-qual
  525, VUS 186.5) fix the units; DARLING's filtered Vendi 0.57 shows empty sets count as 0.
- **Evidence:** Paper 501, 507, 1159-1170. Source `cp_paper_numeric_checks.txt` items 1-2.
- **Confidence:** high. **Sensitivity:** low.
- **Alternative:** per-prompt-relative quality sweep (does not fit 525).
- **Reviews:** both agreed. Unchanged.

## G14. Eval generation: 4096 and unclosed thinking

- **Final:** 4096 covers thinking plus answer. If thinking never closes, the answer is empty and kept (no
  resampling); report the truncation rate per method. `--max_tokens 4096 --thinking on --temperature 1.0
  --top_p 1.0 --n 64`.
- **Why:** max_tokens counts every generated token in vLLM and MLX; vLLM's Qwen3 parser returns empty content; 
  NoveltyBench marks such cases empty. Our 1.7B thinking runs: 0/32 truncated.
- **Evidence:** Paper 428-429. Sources `vllm_test_qwen3_reasoning_parser.py`, `noveltybench_repo_inference.py`.
- **Confidence:** medium. **Sensitivity:** low.
- **Alternative:** count raw thinking as the answer; resample; double the budget.
- **Reviews:** both agreed. Unchanged.

## G15. Reward-model input

- **Final:** Skywork chat template on [user: original prompt without primer or template, assistant: answer with
  think span stripped], no system prompt, one BOS, max 16,384, score = logits[0][0], bf16. `rm_model`, `rm_dtype
  bfloat16` (current).
- **Why:** The paper scores q_k on the original prompt and T = -5 is on this raw scale; the Skywork card gives the
  format. Answers are at most 1024 tokens, so nothing is cut.
- **Evidence:** Paper 313, 397, 423. Source `hf_card_Skywork_Skywork-Reward-V2-Llama-3.1-8B.md`.
- **Confidence:** high. **Sensitivity:** medium (a wrong format shifts scores against T = -5).
- **Alternative:** none.
- **Reviews:** both agreed. Unchanged.

## G16. Embedding inputs

- **Final:** Qwen3-Embedding-0.6B: plain encode, no instruction, last-token pooling, L2-normalised, max 8192, same
  for primers and responses. jina v5 small at eval: text-matching task with its default prompt, normalised.
  d = min(1, 1 - cos). `embed_model` (current code).
- **Why:** The Qwen3-Embedding config has no default prompt; documents need no instruction; response-vs-response
  is symmetric. jina v5 needs a task and text-matching is the symmetric one.
- **Evidence:** Paper 209, 397, 448, 1146. Sources `hf_qwen3_embedding_0.6B_config_sentence_transformers.json`,
  `hf_jina_v5_small_text_matching_config_st.json`.
- **Confidence:** medium. **Sensitivity:** low.
- **Alternative:** Qwen3 STS instruction on both sides; jina clustering task.
- **Reviews:** both agreed. Unchanged.

## G17. Scale-down: prompts per step, lr, number of steps (CHANGED)

- **Final:** B = 8 prompts per step (64 primers, 512 responses), no extra accumulation, lr 1e-6 constant, 200
  optimizer steps over a shuffled subset, D_CP_inter over the other 7 prompts. `prompts_per_step 8`, `g_cp 8`,
  `g_resp 8`, `micro_batch 8`, `learning_rate 1e-6`, `max_steps 200`.
- **New lr rule (replaces "try 2e-6 if reward is flat after 50 steps"):**
  1. Hold out 16 training prompts as a fixed probe set (removed from training), split into two fixed groups of 8 so
     D_CP_inter is computed the same way every time.
  2. At steps 0, 25 and 50, sample 8 primers per probe prompt and score them with the training reward (no gradient).
  3. Compare step 50 with step 0 per prompt (paired): mean difference of the per-prompt mean reward, with standard
     error sd / sqrt(16). Also compare the fraction of responses with q > T.
  4. Move to lr 2e-6 only if neither has moved by more than 2 standard errors AND TRL's logged `kl` (per-token
     mean) is still below about 1e-3. Log grad norm every step (TRL does).
- **Why:** In the paper's notation B counts prompts, so their run is about 165 updates; keeping the update count
  and per-step lr keeps Adam's total movement similar. Each training prompt is seen once and reward level depends
  strongly on the prompt, so the per-step training reward is dominated by which 8 prompts were drawn: "flat after
  50 steps" cannot be read from it. A fixed, paired probe set removes that prompt-to-prompt noise. Under-training is
  the main risk (signal per step is about 5.7x noisier than the paper's), so it needs a real detector.
- **Cost:** each probe pass is 128 primers, 1,024 responses and 128 judge calls; three passes total.
- **Evidence:** Paper 374-378, 423, 870, 925. DARLING Table 6. DeepSeekMath sec. 4.2.
- **Confidence:** medium. **Sensitivity:** high (the largest unavoidable deviation).
- **Alternative:** B = 16 x 100 steps; reading 256 as completions (about 1,317 steps), not supported by the paper.
- **Reviews:** fidelity agreed. Dynamics proposed the probe rule. **Accepted**: the paper is silent on pilot
  rules, so the training-dynamics reason wins, and the reason is sound.

## G18. Baselines DGRPO and DARLING

- **Final DGRPO:** same as CP: G = 8, B = 8, lr 1e-6, beta 0.001, delta 1e-12, T 1.0 / top-p 0.9, max 1024 thinking
  off, T = -5, tau = 1, 200 steps, full FT of the responder, cached references.
- **Final DARLING:** its own recipe: lr 1e-6, 8 rollouts, KL 0.001 k3, max 1024, T 1.0, on-policy, token mean
  (`dapo`), r - mean with no std, raw Skywork x partition diversity (threshold 0.32, all-pairs union-find, 1,022
  tokens per response, floor 0.1). Budget 5x CP = 1000 steps at B = 8; also evaluate its step-200 export.
- **Why:** The paper says one GRPO backbone differing only in reward, and DARLING with its original hyperparameters
  and 10 vs 2 epochs. The DARLING-specific statement wins over the general std-normalisation line.
- **Evidence:** Paper 208, 235, 397, 421-424. Sources `darling_hyperparameters_extract.txt`,
  `darling_repo_partition_reward_modernbert.py`.
- **Confidence:** medium. **Sensitivity:** medium (baseline rows only).
- **Alternative:** DARLING at 200 steps only; DARLING with std normalisation.
- **Reviews:** both agreed. Dynamics added: use the same checkpoint rotation as G20k (1000 full-FT steps would fill
  the disk otherwise). **Accepted.** Neither baseline has a training script yet.

## G19. Seeds and eval runs

- **Final:** one training seed (`seed 0`), one eval run per method with `--n 64`, CI = 1.96 x sd / sqrt(100) over
  per-prompt values, no CI for AUC and VUS. Save generations for re-scoring.
- **Why:** The paper's CIs are over prompts; the ablation reuses Table 1 numbers, so one run per method.
- **Evidence:** Paper 502, 511, 816, 1126, 1302-1304.
- **Confidence:** medium. **Sensitivity:** low.
- **Alternative:** 2-3 seeds of CP and direct (the first thing to add if time allows).
- **Reviews:** both agreed. Unchanged.

## G20a. Hidden top-k and min-p

- **Final:** top-k and min-p off in every sampling call, passed explicitly and recorded. Training policy:
  `top_k=0` (hard-coded). Response server and references: top-k -1 (vLLM) or 0 (MLX, its default) per request.
  Eval: `--response_top_k -1` under vLLM.
- **Why:** Qwen3's generation_config ships top_k 20 and vLLM applies it to omitted fields. A silent top-k 20 cuts
  exactly the diversity we measure. verl passes top_k -1.
- **Evidence:** Paper 423, 428. Sources `hf_qwen3_1.7B_generation_config.json`, `vllm_v0.10.0_config.py`.
- **Confidence:** high. **Sensitivity:** high.
- **Note:** training response and reference requests do not pass top-k today; fine on MLX, a new flag is needed
  for vLLM.
- **Alternative:** top-k 20 (if the authors used vLLM defaults unknowingly).
- **Reviews:** both agreed. Unchanged.

## G20b. Primer sampling at eval

- **Final:** T 1.0, top-p 1.0, top-k off, thinking off, max 512. `--primer_temperature 1.0 --primer_top_p 1.0
  --primer_thinking off --primer_max_tokens 512` (current defaults).
- **Why:** Eval completions use T 1.0 / top-p 1.0 and a primer is a completion; thinking off and 512 keep it the
  same kind of text as in training.
- **Evidence:** Paper 428-430.
- **Confidence:** low. **Sensitivity:** medium.
- **Alternative:** training settings (top-p 0.9); primer thinking on.
- **Reviews:** both agreed. Unchanged.

## G20c. KL gradient form

- **Final:** TRL ratio-corrected k3 (`use_bias_correction_kl=True`, TRL default, no flag).
- **Why:** Matches the written reverse KL; negligible difference at beta 0.001.
- **Evidence:** Source `trl_1.20.0_grpo_excerpts.txt`; verl `low_var_kl`.
- **Confidence:** medium. **Sensitivity:** low.
- **Alternative:** plain k3 (verl, likely the authors' code).
- **Reviews:** both agreed. Unchanged.

## G20d. Full fine-tune memory plan on 48 GB

- **Final:** full FT with fp32 master weights, plus these savings in order, measuring peak memory in a 2-step pilot
  after each:
  1. Load the KL reference in bf16 (TRL builds it in the policy's fp32 dtype: 6.9 GB instead of 3.4 GB).
  2. Load the RM only to score, then free it. `rm_offload` (to CPU) does not lower total RAM on unified memory, but
     it does keep the 16 GB out of Metal's GPU working set, so keep it on until unloading exists.
  3. Freeze the tied embedding / lm_head (Qwen3-1.7B ties them: one 311M-parameter matrix, about 3.7 GB of grads and
     Adam state), or set beta 0.
  4. Fall back to LoRA r 64 / alpha 128, all linear layers, lr 1e-5 (about 10x full-FT lr), adapters in fp32.
- **Budget (GB):** fp32 weights 6.9 + grads 6.9 + Adam 13.8 = 27.5; bf16 ref 3.4; RM 16 (while scoring); embedder
  1.2; response server 4-5 + KV; OS about 4. Peak about 50 while scoring, so steps 1-2 alone are borderline.
- **Evidence:** `check_bf16_rounding.txt`; TRL reference construction; smoke and sizing runs.
- **Confidence:** medium. **Sensitivity:** high (full FT vs LoRA is the second-largest deviation).
- **Alternative:** LoRA from the start; 8-bit or bf16 Adam states (no reliable MPS support known).
- **Reviews:** both agreed. Dynamics added the tied-embedding detail; fidelity asked that LoRA, if used, be
  reported as a deviation. **Both accepted.**

> **ATTENTION:** Metal's default per-process wired limit (about 75% of RAM, about 36 GB) may block step 1-3 before
> RAM runs out. Raising it is a system setting only the owner should change; no script will touch it.

## G20e. Training prompt text and filter

- **Final:** first user turn of `messages`; keep combined score >= 6 AND `is_well_formed`. `cp/data.py` (current).
- **Why:** Gives exactly 21,075 prompts, the paper's count; first turns are all distinct.
- **Evidence:** Paper 402. Source `hf_infinite_chats_scored_README.md`.
- **Confidence:** high. **Sensitivity:** low.
- **Alternative:** `revised_query` or `original_query`.
- **Reviews:** both agreed. Unchanged.

## G20f. Strict vs non-strict thresholds

- **Final:** strict ">" everywhere (deviation > 0.2, quality > threshold, q > T). `cp/metrics.py creative_mask`.
- **Why:** "Exceeding both thresholds" and the training gate use ">". Ties matter only at integer quality steps.
- **Evidence:** Paper 976, 1155, 1160.
- **Confidence:** medium. **Sensitivity:** low.
- **Alternative:** ">=".
- **Reviews:** both agreed. Unchanged.

## G20g. Filtered distinct clusters

- **Final:** partition all 64 responses once (NoveltyBench greedy, threshold 0.102, first 128 tokens), count distinct
  labels among survivors; empty = 0. `cp/metrics.py filtered_distinct` default.
- **Why:** A 101 x 101 sweep makes re-partitioning costly, so one partition is the likely implementation.
- **Evidence:** Paper 1150-1152. Source `noveltybench_repo_partition.py`.
- **Confidence:** low. **Sensitivity:** low.
- **Alternative:** re-partition survivors (`eq_matrix` path).
- **Reviews:** both agreed. Unchanged.

## G20h. Eval quality-judge decoding and failures (CHANGED)

- **Final:** T 0, max 4096, up to 2 retries at T 0.7. A response whose judgment still fails scores quality 0: it
  stays in the quality mean (for the method and for the per-prompt reference threshold alike) and fails every
  quality filter. Report the failure count and, as a side number, the quality mean with failures left out.
  `--judge_temperature 0.0 --judge_max_tokens 4096 --judge_retries 2 --judge_retry_temperature 0.7`; the
  "failure = 0" mode needs a new eval flag (the code now records NaN and leaves it out of the mean).
- **Why:** The authors' stated rule for both of their training judges is that a failed or unparseable judgment
  scores 0, and nothing suggests a different rule for the eval judge. Leaving failures out is NoveltyBench's
  convention, not this paper's. After retries failures should be rare, so the impact is small.
- **Evidence:** Paper 352 (comment), 1097. Sources `noveltybench_repo_summarize.py` (the alternative).
- **Confidence:** low. **Sensitivity:** low.
- **Alternative:** leave failures out of the mean (NoveltyBench; current code).
- **Reviews:** fidelity proposed the change; dynamics agreed with the old choice but gave only "eval-only" as a
  reason. **Accepted the fidelity change** under the rule "paper evidence wins where the paper hints". One of the
  fidelity reasons was not used: the Quality = 0 example at paper 1867 is a response that only repeats the
  question, so it shows a real low score, not a judge failure.

## G20i. DARLING quality sign and normalisation

- **Final:** raw Skywork score including negatives (no shift), no std normalisation. Log the fraction of
  negative-score responses per step. Note in the write-up that negative quality x diversity rewards low diversity.
- **Why:** The paper says DARLING uses raw RM quality and its original recipe; DARLING's code has `add_bias` off.
- **Evidence:** Paper 235, 424. Source `darling_repo_ray_trainer.py`.
- **Confidence:** medium. **Sensitivity:** medium (DARLING row).
- **Alternative:** shift scores positive before multiplying.
- **Reviews:** both agreed. Dynamics added the negative-fraction log. **Accepted.**

## G20j. API transfer settings

- **Final:** T 1.0 (GPT-5 accepts only 1.0), provider-default top-p and reasoning, max 4096 output tokens, answer text
  only. `--temperature 1.0 --max_tokens 4096` with the API model as response model.
- **Why:** Unstated; low priority.
- **Confidence:** low. **Sensitivity:** low.
- **Alternative:** explicit low/high reasoning effort.
- **Reviews:** both agreed. Unchanged.

## G20k. Checkpoints, resume, data order (CHANGED)

- **Final:** evaluate the final checkpoint, no early stopping; shuffle with the run seed; drop the last partial
  batch. For resuming after a pause or crash: save a full resumable checkpoint (weights, optimizer, RNG, trainer
  state) every 10 steps (`save_steps 10`) and keep only the newest one (`save_total_limit 1`). Separately export
  weights only, in bf16 (about 3.4 GB each), at steps 100, 175 and 200 for evaluation (175 is nearest the paper's
  about 165 updates). Resume with the trainer's resume-from-checkpoint; the reference cache is on disk already, and
  `reward_log.jsonl` lines for re-run steps should be de-duplicated by step.
- **Why:** A full-FT resumable checkpoint is about 21 GB (fp32 weights 6.9 + Adam 13.8). With `save_steps 25` and no
  limit, 200 steps write 8 of them (about 165 GB), and the disk (56 GiB free) fills on the third save. HF rotates
  after writing the new one, so peak is about 42 GB of checkpoints plus the exports and the final save (about
  49 GB at step 200). Steps are slow (512 responses and 64 judge calls each), and a pause (for example grader usage
  limits) would lose up to 24 steps at 25; at 10 it loses at most 9.
- **Evidence:** Paper 423, 1969. `df` on the project volume.
- **Confidence:** medium. **Sensitivity:** low for results; high for whether the run finishes.
- **Alternative:** also evaluate more intermediate exports.
- **Reviews:** fidelity agreed with the old choice. Dynamics proposed the change with a concrete failure.
  **Accepted**: the paper is silent on checkpointing, and the disk arithmetic is right. Needs new flags
  (`save_total_limit`, resume, weight exports). Run CP, DGRPO and DARLING one after another and clear each run's
  full checkpoint once its exports exist.

## G20l. Zero-variance groups

- **Final:** keep them (A = 0, only the KL term acts), no resampling; log the fraction per step. Needs a new field
  in `reward_log.jsonl`.
- **Why:** The paper has no dynamic sampling. The log shows whether the direct-address gate or the T = -5 gate
  wastes whole steps.
- **Confidence:** high. **Sensitivity:** low (unless the fraction is large).
- **Alternative:** DAPO dynamic sampling.
- **Reviews:** both agreed. Unchanged.

## G20m. Train/eval prompt overlap

- **Final:** check Infinite-Chats prompts against the 100 NoveltyBench prompts (exact match and embedding
  cos > 0.95), drop matches from training, report the count. A data-prep step, not in `train_cp.py`.
- **Why:** Not discussed; overlap should be near zero (curated vs WildChat), and dropping a few costs nothing.
- **Confidence:** medium. **Sensitivity:** low.
- **Alternative:** no check (literal).
- **Reviews:** both agreed. Fidelity: report the count as a small deviation. Unchanged otherwise.

## G20n. System prompt

- **Final:** no system prompt for any model (policy, responder, RM, judges). Current code.
- **Why:** None is mentioned; the Skywork card says none; the templates are single user turns.
- **Confidence:** high. **Sensitivity:** low.
- **Alternative:** Qwen default system prompt.
- **Reviews:** both agreed. Unchanged.

## G20o. Importance-ratio level

- **Final:** token level (`importance_sampling_level="token"`, current).
- **Why:** The paper's sequence ratio is a product over tokens; its gradient is A * sum_t grad log pi. TRL
  "sequence" (GSPO) is length-normalised, a different objective.
- **Confidence:** high. **Sensitivity:** low.
- **Alternative:** sequence level (GSPO).
- **Reviews:** both agreed. Unchanged.

## G20p. Name clash: `delta`

- **Final:** our `--delta` goes only to `CPRewardConfig`; TRL's `GRPOConfig.delta` (a ratio clamp) stays None. Add a
  startup assert.
- **Why:** A ratio clamp of 1e-12 would freeze learning; mixing them up would be silent.
- **Confidence:** high. **Sensitivity:** medium (if mixed up).
- **Alternative:** none.
- **Reviews:** both agreed. Dynamics added the assert. **Accepted.**

## G20q. Long training prompts

- **Final:** no prompt-length filter for CP; log the primer-input token length; drop prompts over 2048 tokens only if
  a step runs out of memory, and record it. TRL 1.20 has no `max_prompt_length`, so nothing is cut silently.
- **Why:** The paper keeps all 21,075 prompts; DARLING's 512-token filter is its own recipe.
- **Confidence:** medium. **Sensitivity:** low.
- **Alternative:** DARLING-style 512-token filter.
- **Reviews:** both agreed. Unchanged.

---

## G21. Remote graders (owner decision 2026-12-22)

- **Final:** the training grader is the paper's Llama-3.3-70B-Instruct and the eval judge the paper's
  Qwen3-235B-A22B-Instruct-2507, both on OpenRouter, each pinned to one DeepInfra endpoint with fallbacks off
  (`deepinfra/turbo` for the 70B, `deepinfra/fp8` for the 235B). The key is read at run time and never printed.
- **Gaps we fill:** (1) both endpoints serve fp8 weights; the paper does not state the precision it served.
  (2) Temperature 0 on a shared, batched endpoint is greedy but not bit-repeatable: the same request can get a
  slightly different grade later. The answer caches (R5, judge.jsonl at eval) keep the first answer, and
  judge_identity.json in the output dir (training) or run dir (eval) stops a restart with another grader (exit 78).
  (3) A fatal-looking answer in the middle of a run (HTTP 401 / 403 / 404 after the setup worked, or a 400 that
  the provider sent on) is retried 5 times with long waits and checked with OpenRouter's free GET /key before the
  run stops; a 400 / 403 / 404 the provider keeps sending for one request while everything else works becomes a
  failed answer (G10 at training, G20h at eval), at most 8 in a row. (4) Credit and spending-limit answers are
  waited out, with a notice that names the limit and where to fix it. (5) Every 10 steps the cost ledger is
  compared with the key's billed total.
- **Confidence:** high (owner decision). **Sensitivity:** medium (grader noise moves J_CP and quality a little).

---

## G22. Minors check (owner rule, not negotiable)

- **Final:** before a training step generates anything, every prompt of the step that has no verdict yet is
  classified by the training grader (MINOR_SEXUAL=YES / NO). YES, a refusal, or an answer still unparseable after 2
  retries counts as YES: the prompt goes on the discard list and is swapped for the next prompt of a fixed pool
  (the epoch-1 order beyond max_steps), checked the same way. A prompt already on the discard list is swapped
  without a new question. If the pool is used up, the prompt is withheld: its text is replaced by a placeholder
  before generation, it gets advantage 0, its primers carry no loss and are left out of D_CP_inter. No upfront pass
  over the dataset. On by default; turning it off needs two flags. Verdicts carry the grader and the question
  wording, so a NO from another grader is asked again.
- **Our choices:** the answer parse is lenient about form and strict about content; the pool and the placeholder.
- **Confidence:** high (owner rule). **Sensitivity:** low (1 of the first 40 prompts was flagged in the live check).

---

## Record of challenges

| Gap | Reviewer | Proposal | Decision | Reason |
|---|---|---|---|---|
| G17 | dynamics | fixed paired probe set for the lr decision | accepted | paper silent; per-step reward is dominated by prompt choice |
| G20k | dynamics | save every 10, keep 1, bf16 exports at 100/175/200 | accepted | disk fills on the 3rd save otherwise; pauses lose fewer steps |
| G20h | fidelity | still-failing eval judgments score 0 | accepted | authors' own stated failure rule; dynamics gave no counter-reason |
| G20h | dynamics | keep "leave out" | rejected | conflicts with paper hint (rule: paper evidence wins) |
| G10 | dynamics | mask failed primers if failure > 2% | accepted as pilot fallback | default stays the paper's 0 rule |
| G18 | dynamics | same checkpoint rotation for DARLING | accepted | 1000 steps of 21 GB checkpoints |
| G20d | both | tied-embedding detail; report LoRA as deviation | accepted | no conflict |
| G20i | dynamics | log negative-score fraction | accepted | measures the side effect |
| G20p | dynamics | startup assert | accepted | cheap guard |
| G2, G3, G7 | dynamics | log KL, group std, primer length | already logged | no change needed |
