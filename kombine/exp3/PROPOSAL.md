# Exp 3 proposal (DRAFT for agent review): does Creative Priming help on Kombine?

Drafted 2026-12-29 05:44 AEDT by the original Desktop session (socket 69347, author of score2.py and metrics.py). The owner directed it [owner's words redacted].
STATUS: FROZEN (see the freeze commit), before anyone read Stage 2 judgments. Reviewed by the fork/Paseo agent (41060, which owns gen.py and the judges) and by Codex (a0b4b4e2, read-only). From now on, only corrections of fact, or bug fixes to code that has seen no Exp 3 outcome, are allowed, each stated as such. The owner may switch k=8 to k=6 (R18), but only before generation starts.

## Question
Does the trained Creative Priming primer (models_lambda/cp_dev_s200) make Kombine blends better than no primer, for Qwen3-1.7B? "Better" means Kombine's two axes together: blends that are more original, and still valid by Kombine's own judge prompt (Fig 17).

## Why a new run (not the Stage 2 screen)
- Stage 2 made cp_untrained the only inferential test. The owner's question is about the real method, cp_trained.
- Stage 2 judges only 4 of 8 artifacts per cell, so the test is coarse.
- Stage 2 reuses the Exp 1 artifacts that selected this contrast.

## Arms and data (fresh)
Two arms only: direct and cp_trained. The same 18 non-leak Fig 4 items are the only items available (Kombine's full set is unreleased). k=8 per item and arm, with NEW seeds (a new SHA-256 salt), as a fresh run. That gives 288 rows. Generation is the new gen3.py (R12), local MLX, no spend, about 2 to 2.5 h.
Disclosed: this is new samples on the same items, not new items. Generalisation to other pairs is not tested.

## Endpoints (both registered; the verdict needs both)
- E1, VALIDITY: per item, the share of VALID blends (Fig 17 verbatim, the same 3-Claude panel as Stage 2, majority G and V). All 8 artifacts per cell are judged: 288 x 3 = 864 claude -p calls, no OpenRouter.
- E2, ORIGINALITY: within-arm M3 dispersion (metrics.py unchanged), equal-n, computed on the generic space TRUNCATED to its first 8 words. This is Exp 1's post-hoc L1, now registered, because the trained primer's generic spaces were 1.44x longer. The full-text M3 and the Amendment 9 length flag are reported too.

## Tests (paired over 18 items)
- E1: exact sign-flip permutation test (all 2^18 flips) on the per-item mean VALID difference, cp_trained - direct, two-sided. The sign count is reported alongside.
- E2: one-sided sign test, cp_trained > direct, at least 13/18 (as Exp 1).

## Revision v2 (adopted from the fork session's review, 41060; no Stage 2 judgment read by anyone)
R1. NOT WORSE is a real non-inferiority test. The lower bound of the two-sided 90% CI of the mean per-item VALID difference (cp_trained - direct) must be above -0.10. 90% two-sided equals a one-sided 5% test, matching our one-sided 0.05 elsewhere. The CI is a percentile bootstrap over items, 10000 reps, seed 20261229. Margin -0.10 means about 1 blend in 10 fewer valid, the most loss we would call "not worse". It is fixed now, before data.
  Power disclosure, computed before data: with a per-item sd of 0.25 and n=18, P(pass) is about 0.52 if the true difference is 0, and about 0.82 if it is +0.05. So "non-inferiority not shown" is likely even when the arms are equal. In that case the wording is "no detected validity cost, non-inferiority not shown", and the verdict maps to NO DETECTABLE BENEFIT, not HELPS.
R2. E1's test is the exact 2^18 sign-flip on the mean difference; zero differences contribute nothing. The sign count is reported.
R3. Two arms only; cp_untrained stays out.
R4. k=8, all 8 judged (864 calls). E2 needs k>=6 for m=5, and 1/8 steps are needed for E1 power. Disclosed to the owner, who may veto.
R5. E1 denominator is intention-to-treat: the VALID share over ALL 8 rows per cell. An unparsed or truncated blend counts as NOT VALID; it is not sent to the judges. Parsed-only is reported as a sensitivity.
R6. The 8-word truncation for E2 was chosen post hoc in Exp 1, from word-count percentiles seen before L1 was computed. It is registered now on fresh data.
R7. cp_trained primers are regenerated under the new salt, never reused. Decoding, token budgets and primer retries are as in gen.py, stated in the freeze commit. A primer failure is recorded and never scored as primed.
R8. Preconditions carried over: truncation <=5% in every arm, the min-parsed rule (Exp 1's R1: >=6 parsed per cell for E2), primer failures reported. If any fails, the verdict is NOT VALID.
R9. Descriptives with no verdict: per-judge E1 (Haiku 4.5 alone, the paper's judge), coinage rate (R4 regex), and the VALID rate among exact cyborg copies vs non-copies, per arm.
R10. LENGTH-SENSITIVE: an OLS linear probability model, VALID(0/1) ~ arm + log(generic_space words) + item fixed effects, with an item-cluster bootstrap CI. The label is added if sign(arm coef) != sign(raw mean diff). The CI is reported.
R11. Sequencing: check that no other MLX job is running and that iogpu.wired_limit_mb is 40960. Judging starts only after gen prints DONE and the file hash is pinned in a commit. score3.py tests include a planted parse-failure case for R5.
R12. Generation code (correction of fact; the fork found it, and I verified it in src/gen.py lines 72 and 84). gen.py has no arms flag and no salt. Its seeds come from Python's hash() of a tuple of strings, which is randomised per process (PYTHONHASHSEED is never set). Exp 1 samples are therefore not seed-reproducible. The scored data is unaffected. Exp 3 uses a NEW file, gen3.py, copied from gen.py, which is never edited:
  - ARMS=("direct","cp_trained");
  - seeds = sha256 over ("exp3-20261229", pair_id, arm, sample[, "primer", try]), as in gen2.py's seed_of;
  - a seed field in every row;
  - out path exp3/results/gen3.jsonl.
  Exp 1 files stay untouched. Expected time is 2 to 2.5 h, since Exp 1 took 180.5 min for 3 arms x 19 items.

## Revision v3 (adopted from Codex's review of d79bac2, read in Codex's own Paseo log; the fork's relay matches it)
R13. Margin rationale. -0.10 is chosen for FEASIBILITY, not because a 10-point validity loss is harmless. With 18 items at 8 per cell, the 90% CI half-width is about 0.10 (se about 0.059 at sd 0.25), so a tighter margin could not be shown even with no loss at all. The positive verdict must therefore always carry the margin: "validity loss, if any, bounded at 10 points". It is never "no validity loss".
R14. The sign-flip test is exact for the SHARP null (no effect on any item; item labels exchangeable), not for a weak "average effect = 0" null when item effects differ. The inferential unit is the 18 items, never the 144 or 288 blends.
R15. Estimand: the full CP pipeline package. direct gets the bare Fig 11 prompt. cp_trained gets RESPONSE_TEMPLATE wrapping the prompt, plus a primer written from the task-only input (src/gen.py lines 50-81). So the claim is about the package (wrapper + primer + input asymmetry), not the primer text alone. Nothing is attributed to RL training, since there is no untrained arm.
R16. Headline level. E1 + E2 together mean "more dispersed outputs, with no detected aggregate validity loss beyond the margin". They do NOT mean "extra dispersion among VALID blends". No VALID-only M3 is computed as an arm comparison, because its reference set moves with each arm's VALID rate. If shown at all, it is descriptive only.
R17. E2 is named "M3 dispersion of 8-word generic-space prefixes". The split is Python str.split() on whitespace, with punctuation kept attached, re-joined with single spaces (as src/posthoc_length.py line 53). Strings under 8 words are used whole. The fraction under 8 words is reported by arm. This validates a metric selected after Exp 1 on fresh data; it is not a general originality measure. Full-text M3 and the Amendment 9 length flag are reported alongside.
R18. Volume, stated correctly. 288 generations is 2/3 of Exp 1's 432, not half. 864 judge calls is 1.33x Stage 2's 648. k=6 would give 216 generations and 648 calls, with M3 then using all 5 of 5 other samples. We keep k=8 for E1 precision (1/8 steps) and E2 equal-n headroom. The owner is told and may veto in favour of k=6, but only before generation starts.

R19. Which uncertainty the CI carries (Codex's point, relayed by the fork). The PRIMARY CI for NI is the percentile bootstrap over the 18 PAIRED per-item differences (cp_trained - direct), never resampling the arms independently. It treats the items as a sample from Kombine-style blending pairs, of which Kombine's own full set, about 30 and unreleased, is the target the owner cares about. Each per-item difference already carries its own generation noise. This is the more conservative choice, and it is the one the R1 power figure (0.52) was computed for.
  The fork proposed a within-cell stratified bootstrap as the primary instead. We keep it only as a SENSITIVITY, conditional on these 18 fixed items: resample the 8 artifacts inside each item x arm cell, 10000 reps, seed 20261229. Making it primary would narrow the CI and make NI easier to pass, so it may inform but never decide the verdict. The small-n caveat (18 items) is stated with the primary.
  Neither interval captures judge-sampling noise (each VALID is one majority of 3 single calls) or how the Fig 4 items were selected. The R14 permutation test is for the sharp null on these 18 items.

## Verdict (pre-declared, exhaustive, with precedence; v4 from the fork's overlap catch)
Inputs:
- E2PASS = E2 sign test >= 13/18 (min-parsed rule; R2 fallback as in Exp 1).
- NEG / POS = E1 permutation p < 0.05 (two-sided), with mean < 0 / mean > 0.
- NI = lower bound of the 90% bootstrap CI > -0.10.
Rules are checked in this order, and the first match wins:
1. Any precondition fails -> NOT VALID.
2. E2PASS and NEG -> TRADE-OFF: "higher 8-word prefix dispersion; validity harm detected (mean d, 90% CI [a, b], p)". It states whether the CI lies within the 10-point margin.
3. E2PASS and NI -> HELPS: "higher 8-word prefix dispersion, and Fig 17-panel validity non-inferior within 10 points". Never "better blends"; the same items mean no item generalisation.
4. E2PASS -> DISPERSION GAIN, VALIDITY UNRESOLVED: "no detected validity cost, non-inferiority not shown". This counts as NO DETECTABLE BENEFIT for the owner's question.
5. NEG -> HURTS: "validity harm detected; dispersion gain not detected".
6. POS -> VALIDITY GAIN ONLY: "validity higher; dispersion gain not detected".
7. Otherwise -> NO DETECTABLE DIFFERENCE. This is not equivalence.
Every label prints the E1 mean, its 90% CI, the permutation p and the sign count, plus E2's sign count and p. So the CI and the permutation test can always be read side by side.
Length sensitivity for E1: per R10.

## Guards
- Selector vs evaluator. The trained primer's reward used a Llama-3.3-70B primer judge (configs/gpu_cp_dev_*.yaml, judge_model) and Qwen3-Embedding diversity. The judges here are Claude, and dispersion is MiniLM. Neither selected anything, so this is clean.
- Blind. Judges never see the arm or the primer. The scorer is tested on synthetic data before any real row is read.
- Prior-art status for the question: PARTIALLY SEARCHED; no novelty claim.
- Scope: one 1.7B model, 18 items, an all-Claude panel (not the paper's), no Table 7 comparison.

## Roles (proposed)
- Generation: the Paseo Claude agent that owns gen.py.
- Judging: the fork session (41060) that owns judge.py.
- Scorer score3.py and its tests: this session.
- Critique: Codex (read-only).

## Open questions for reviewers
1. Is the margin of -0.10 right, or should "not worse" be the point estimate >= 0?
2. Is a permutation test for E1 better than the sign test (power with 8 per cell)?
3. Should cp_untrained be included as a third arm (+50% cost), or kept out?
4. Is the 864-call volume acceptable, given the call budget? The alternative is 6 per cell (648 calls).

## Amendment A1 (2026-12-29 05:54 AEDT). Made after the freeze, but before ANY Exp 3 data exists and before anyone read Stage 2. Strictly more conservative.
Trigger: Codex, relayed by the fork, noted that within-cell resampling of 8 binary outcomes cannot vary in 0/8 or 8/8 cells. I then checked the PRIMARY item bootstrap by simulation (exp3/ni_calibration_sim.py: 2000 sims, 18 items, k=8, Beta-distributed item rates). At a true difference of -0.099 (the margin), the percentile item bootstrap passed NI 6.4% of the time, against a nominal 5%. With strong item heterogeneity the over-pass rate was higher; that case's true difference was -0.092 because of clipping at 0.
Rule change: NOT WORSE now requires BOTH lower bounds to be above -0.10:
- (i) the item bootstrap of paired differences (R19 primary);
- (ii) a Jeffreys-smoothed parametric bootstrap with items fixed: each rep draws every cell's count from Binomial(8, (k+0.5)/9); 10000 reps, seed 20261229.
In the simulation this gave a false-pass rate of 4.5% at the margin. Power when there is truly no difference was 0.59 and 0.67 (item-only: 0.63 and 0.72). If the two bounds disagree, rule 4 applies (DISPERSION GAIN, VALIDITY UNRESOLVED), and both are printed.
Reported, no say in the verdict:
- the paired t-interval (calibrated at 4.75% at the margin in the same simulation);
- the nonparametric within-cell bootstrap, plus the count of boundary cells (0/8 or 8/8) per arm. A narrow or zero-width interval is never read as strong NI.
score3.py tests: in an all-boundary case (every cell 8/8 in both arms), the smoothed bound must have non-zero width. The planted parse-failure case (R5) stays.

## Note N1 (2026-12-29 05:55 AEDT; pre-data; implements R18, no design change)
Generation is local and free, so gen3 starts now at k=8, keeping the owner's k=6 option open until judging starts. If the owner picks k=6, the rule is fixed now: only samples 0-5 of every item x arm cell are used for E1 and E2, and the rest are never judged or scored. The deadline for the owner's choice therefore moves from "before generation" to "before judging starts".
gen3.py at f2b143e (shasum 4645fbd2) was reviewed against src/gen.py (15d91751, untouched). The diff is only: 2 arms, the salt, gen2's seed_of, seed and primer_seeds fields, and the default paths. Primer failures are written as parse_error "primer_generation_failed", and they count as NOT VALID under R5 (intention-to-treat).
The R19 wording for RESULTS: the item bootstrap's "wider population" is Fig 4-selected pairs, so it is an approximation, not a random sample of Kombine's ~30.

## Clarification C1 (2026-12-29 05:58 AEDT; pre-data; a reading of the frozen text, not a change)
R8 says the min-parsed rule is "carried over" from Exp 1, and the verdict inputs say "min-parsed rule; R2 fallback as in Exp 1". So an item with fewer than 6 parsed rows in either arm is EXCLUDED from E2, and the R2 exact-binomial fallback applies to the remaining n, as in Exp 1. It does not invalidate the run. Only the truncation gate (<=5% in every arm) is a run-level NOT VALID precondition. Primer failures are reported, and they count NOT VALID in E1 (ITT).
