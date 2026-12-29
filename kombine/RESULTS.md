# Kombine x Creative Priming, Stage 1 results

Written 2026-12-28 23:37 AEDT. Design: PREREGISTRATION.md, frozen at Amendment 9 (scorer commit 1e34e78).
Data: results/gen.jsonl, 456 rows, generated 20:31 to 23:32 AEDT, never resumed.

## Verification (three independent routes, all agree)
1. Frozen scorer, run by this session: results/score_stage1_dbf40402.txt.
2. Same scorer, run by the Desktop Claude session: identical output (99-line section shasum
   39d406f2..., metrics.py shasum 6c42c707...).
3. From-scratch reimplementation of the primary by a Codex agent, without metrics.py: 17+/1-,
   mean +0.20587, length 17/18 longer, median length ratio 1.4440. Matches.

## Preconditions: all pass
Truncation 0% in every arm. Parsed: direct 151/152, cp_untrained 150/152, cp_trained 151/152.
Zero primer generation failures. 2 primers that answered the task were caught and regenerated.
Primers relaying the prompt's own example: 1.3% untrained, 0.7% trained.

## Registered verdicts
| Test | Equal-n sign | p (one-sided) | Length (treated/direct) | Verdict |
|---|---|---|---|---|
| PRIMARY cp_trained > direct | 17+/1- (n=18) | 0.00007 | longer 17/18, median ratio 1.444 | **DISPERSION DIFFERENCE, CONFOUNDED WITH LENGTH** |
| SECONDARY cp_untrained > direct | 15+/3- (n=18) | 0.0038 | longer 12/17 (p=0.072), ratio 1.207 | **EFFECT**; length confound weakened, not excluded |

**Stage 2: not eligible** (the primary is length-confounded). No spend.

Plain meaning. With a task-only primer, priming makes a 1.7B model's generic spaces more varied
across samples. With the trained primer that comes together with much longer generic spaces, and
padding alone can win this measure, so no claim about ideas converging less. With the untrained
primer the variety rise is registered as an effect: "less convergent generic spaces", NOT better,
valid or more creative blends.

## Exploratory (no claims, sign counts only)
- Response reasoning is ~2,300 chars SHORTER under priming, 0+/18- in BOTH primed arms. The most
  consistent pattern in the data.
- Within-arm inventive-multiple rate is lower under priming (trained: 3+/12-/3 at the paper's theta).
- Primed generic spaces sit relatively CLOSER to their own inputs vs a random-entity null
  (trained 2+/16-).
- Training contrast cp_trained > cp_untrained: 16+/2- (equal n).

## Scope and evidence level
Measured; the secondary is controlled (beats a calibrated null, full set, spread reported). Not
checked for novelty. Covers 18 of Kombine's blending items (Fig 4, leak item excluded), one 1.7B
response model, one selected checkpoint, and a task-only primer input, which is a labelled
deviation from published CP. Not comparable to Kombine's leaderboard (their originality pool is 35
models).

## Finding from setup, before any data
Fed the full Fig 11 prompt, the primer model wrote a blend instead of advice: 10/10 untrained,
10/10 trained (1.7B, 10 items). This is an expected instruction-hierarchy failure, not a result
about CP at 8B.

## Post-hoc notes (added 2026-12-28 23:38 AEDT). EXPLORATORY: none of this changes a registered verdict.

**Length (Desktop session, plan committed before computing: 559fae4, results cc38a92, posthoc/).**
Truncating every generic space to its first 8 words and rerunning the equal-n test: primary 18+/0-,
secondary 13+/5- (p=0.048), training 17+/1-. A regression of per-response rho on item FE + arm +
log(words), item-cluster bootstrap: primary +0.219 [+0.166, +0.270], secondary +0.088
[+0.043, +0.139], training +0.131 [+0.095, +0.165]. In the real data, longer generic spaces are LESS
dispersed (log(words) -0.079 [-0.111, -0.051]), the opposite of the padding fixture behind the flag.
So the registered length flag was probably over-conservative here. The registered verdicts stand,
but length does not appear to explain the dispersion difference.

**The baseline copies the prompt's own example.** Without a primer, the model returned Fig 11's
worked example generic space verbatim ("a functional system whose parts can fail and be replaced")
in 18/143 responses (12.6%). With primers: 3/142 (2.1%) untrained, 6/143 (4.2%) trained. Starting
"a/the ... system": 87% direct, 70% untrained, 27% trained. This is the anchoring-on-example-output
that CP's paper describes, here produced by the benchmark's own prompt.
With those verbatim copies removed (equal-n, 200 reps, seed 20261228): trained 13+/1- (n=14,
p=0.0009), untrained 11+/3- (n=14, p=0.029). 4 items fall below 6 samples because direct copied the
example 3+ times out of 8. The dispersion gain is not only escaping the copy.

**Different structures, or different words? (qualitative read of 4 items x 3 arms, by eye.)**
- direct: one structure reworded ("a system that balances X with Y").
- cp_untrained: mostly the SAME structure in more varied words ("dynamic system of ... feedback /
  balance"). Its gain looks largely like phrasing variety.
- cp_trained: often genuinely DIFFERENT structures ("the contested border of ethical
  jurisdiction", risk as the currency of responsibility, a temporal lattice), but also
  pseudo-technical coinages ("Resonant Chrono-Scalar Field (RCF)", quantum entanglement in the
  immune system). 13/143 (9.1%) open with a coined name or acronym, which the Fig 11 prompt
  explicitly forbids; 0 in the other arms. Some of the trained arm's dispersion is rule-breaking
  jargon. That is "incoherent novelty" in the sense of Amendment 6's guard, and only the Stage 2
  judges could separate it from good blends.

**Caveats from the Desktop session.** (1) MiniLM is wording-sensitive. Distinct two-word openings:
direct 11, untrained 31, trained 67. The headline "less convergent generic spaces" covers phrasing
and idea variety alike, and nothing stronger is claimed. (2) cp_dev_s200 was RL-trained with a
response-diversity reward from Qwen3-Embedding-0.6B (cp/cp_reward.py). That is a different
embedder, so selector != evaluator holds, but the primary's direction is partly expected by
training. The untrained primer is the cleaner evidence about priming itself.

**Candidate next questions (to preregister, not claims):**
a) Does Kombine's in-prompt worked example cause measurable convergence? (prompt with vs without the
   cyborg example, no priming.)
b) Does the trained primer's extra dispersion survive the Fig 17 utility judge, or is it the
   jargon?
