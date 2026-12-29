# Post-hoc exploratory length check: results (session bf0dff, 2026-12-28 ~23:45 AEDT)

POST-HOC EXPLORATORY. Cannot change any registered verdict (PRIMARY stays "confounded with
length"; SECONDARY stays "registered EFFECT; length confound weakened, not excluded").
Plan committed before computing: ../POSTHOC_LENGTH_PLAN.md (559fae4). Raw outputs in this folder.

## Planned (L1, L4), per the plan's fixed interpretation rule
Reproduction check passed (+0.2059 17+/1-, +0.0881 15+/3-).

| comparison | L1 first-8-words, equal-n | L4 arm coef, no length | L4 arm coef, with log(words) |
|---|---|---|---|
| cp_trained - direct | +0.256, 18+/0- | +0.206 [+0.148, +0.261] | +0.219 [+0.166, +0.270] |
| cp_untrained - direct | +0.078, 13+/5-, p=0.048 | +0.089 [+0.043, +0.140] | +0.088 [+0.043, +0.139] |
| cp_trained - cp_untrained | +0.178, 17+/1- | +0.117 [+0.078, +0.153] | +0.131 [+0.095, +0.165] |

log(words) coefficient: -0.079 [-0.111, -0.051]. In this data LONGER generic spaces are LESS
dispersed, the opposite of the synthetic padding fixture that motivated the length flag.
Plan rule: L1 survives AND L4 excludes 0 for all three -> "not explained by generic_space length,
by two routes".

## Added after seeing L1/L4 (NOT in plan)
Because short responses are the more dispersed ones and L1 left 18-19 primed responses under 8
words whole: drop every response under 8 words, so after truncation every response is exactly 8
words. Equal-n, R2 fallback (items fall below 6 parsed): PRIMARY 17+/0- (17 items), SECONDARY
12+/4- p=0.038 (16 items), training contrast 15+/0- (15 items). Full text with short dropped:
14+/3- p=0.006, 13+/3- p=0.011, 13+/2- p=0.004.

## Caveats found during this check (open, not resolved)
1. Wording, not length. Distinct two-word openings of generic_space (leak item excluded):
   direct 11 of 143 (61 start "a system"), cp_untrained 31 of 142, cp_trained 67 of 143.
   MiniLM is sensitive to wording, and L1 (first 8 words) weights openings heavily; the primary
   rose under truncation. So these checks cannot separate idea variety from phrasing or template
   variety. "Less convergent generic spaces" (the registered headline) covers both.
2. Trained on the construct. cp_dev_s200 was RL-trained with response-diversity reward terms
   computed with Qwen3-Embedding-0.6B (cp/cp_reward.py), checkpoint chosen on NoveltyBench. Not the
   same embedder as MiniLM and not Kombine data, so selector != evaluator holds; but the trained
   primer was optimised to spread responses in an embedding space, so the primary direction is
   expected by training. The untrained primer (secondary) carries no such optimisation.

## Vacuous-opening count (POST HOC, 2026-12-29 ~05:20; plan 379b689 before computing)
Script: vacuous_count.py; output: vacuous_count_output.txt. Rule: generic_space starts with "both ".
- Exp 2: original 0/140, no_example 22/143 (15.4%, 9 items), swapped 0/144. Per item, no_example > original 9+/0-, p=0.002 (post hoc).
- Exp 1: 0 in every arm (direct, cp_untrained, cp_trained).
Reading (no claim): the example's format did more than set wording. Without it, the model often fell back on the "both X" form the prompt calls vacuous; one answer is the prompt's own vacuous example, "both involve change", word for word. A read of the 22 (mine, anecdotal) finds a mix: some specific, many generic ("both involve energy", "both involve transformation"). A string proxy, not a vacuity judge. It suggests removing the example may cost utility, so a dispersion gain from removal would not have been a pure win. The CP arms in Exp 1 show none of this.
