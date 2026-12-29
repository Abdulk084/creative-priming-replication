# Preregistration: does Creative Priming help on Kombine's blending task?

Written 2026-12-28 BEFORE any statistic exists. Origin: Sam Schapiro asked Kenneth Stanley
publicly (X, 11 Nov 2026) whether creative priming improves Kombine; Stanley replied it "would be
interesting to try". Neither group appears to have run it. Creative Priming, Stanley and Lila are
not mentioned anywhere in the Kombine paper (checked arXiv 2509.21043v6 full text).

## Scope: BLENDING ONLY, and why that is the right task rather than a convenience

Kombine has three tasks. Only the blending prompt (Fig 11) and blend judge (Fig 17) were obtained
verbatim; association (Fig 9) and analogy (Fig 10) came through only as a summary, so they are NOT
implemented. That is the practical reason. The substantive reason is better:

Kombine's own results make blending the task where the method should bite.
- Valid generic spaces on blends: **43.4%** averaged over 35 models (their Table 10). The paper
  calls this the abstraction bottleneck.
- Blends are **14.3x** more likely than analogies to reuse another model's invented properties
  (37.3% vs 2.6% at tau=2).
- Humans score 7.4 on blending vs 19.1 on analogy (their Table 7) - their weakest task too.

Creative Priming's claim is that anchoring on prior creative OUTPUT causes convergence, and that
priming on PROCESS escapes it. Kombine's blending task is a measured instance of exactly that
convergence. The hypothesis is therefore narrow and falsifiable, and it comes from their data.

## The reference-pool problem, stated before it can be spun

Kombine's originality rho(e) is the mean cosine distance to the m=5 nearest neighbours among added
elements **that all the other models produced for the same item**. That pool is not released.

Consequence, accepted up front: **no number from this work can be placed on Kombine's Table 7.**
A relative metric moves when its reference moves. What survives is the PAIRED, within-study
comparison - same model, same pairs, same pool, primed vs unprimed - which is precisely the
question that was asked. Any sentence of the form "we scored X on Kombine" is barred. The only
permitted form is "primed minus unprimed, on our own pool, was X".

Their threshold theta = 0.674 is the 99th percentile of property-pair similarity **in their pool**.
Ours will differ. We recompute our own 99th percentile and report BOTH, and we never call ours
"the Kombine threshold".

## Arms

Same model, same pairs, same decoding, one difference.
- `direct` - the Fig 11 blend prompt alone.
- `primed` - a primer generated for the item by the primer model, then the Fig 11 blend prompt.
Model: Qwen3-1.7B-bf16 via local MLX (the replication's answerer). Decoding per Kombine Sec 3.5,
verbatim: "temperature T=0.9 with top-p and top-k parameters disabled and reasoning level left at
default". Samples per item: not stated in their paper; we fix k=4 and say so.

## Entity pairs

Kombine uses 283 entities over 21 domains, pairs drawn from DIFFERENT domains, "randomly sampled";
no seed or algorithm is given. We only recovered 3 entities per domain verbatim (63 total), so our
pool is a documented SUBSET, not theirs. Pairs: cross-domain, fixed seed, N = 60 pairs, drawn once
and shared identically by both arms.

## Measures, all computable with no API spend

1. **Structural rate** - share of blends carrying >=1 "uv" AND >=1 "emergent" triple. Parsed from
   the model's own tags.
2. **Surprise** - mean cosine distance of `generic_space` from each input entity (all-MiniLM-L6-v2,
   the paper's default embedder).
3. **Originality** - rho over `generic_space` sentences, m=5, computed within our own pooled arms.
4. **Inventive homogeneity** - tau=2 multiple rate between the two arms' concepts, at both their
   theta=0.674 and our own recomputed 99th percentile.

## Required controls, fixed now

- **C1 SELF-REPORT (the one that can void measure 1).** The "uv"/"emergent" tags are written by the
  model being evaluated. The model is the selector; it cannot be the evaluator. Measure 1 therefore
  tests whether priming changes what the model CLAIMS, not whether the blend is good. Validity needs
  the Fig 17 judge panel, which costs money and is Stage 2. Stage 1 may never say "better blends".
- **C2 LENGTH / TRIPLE COUNT.** Primers are long; primed outputs may carry more triples, and more
  triples mean more chances of any tag. Every measure-1 result must be reported conditioned on
  triple count, and the triple-count difference reported separately.
- **C3 EMBEDDING NULL.** Cosine between non-negative embeddings is high by default. Measure 2 is
  reported against a null: distance from the SAME generic_space to two randomly chosen other-item
  entities. Report the difference, never the raw cosine.
- **C4 PAIRED, NOT TWO MEANS.** Every comparison is per-item paired: report the mean difference,
  its spread, and the sign count out of 60. Two means side by side are not a result.
- **C5 PARSE FAILURE IS DATA.** Items where a model emits unparseable JSON are counted and reported
  per arm, not silently dropped. A primer that breaks format would otherwise look like a win.

## Decision rule, fixed now

Priming is said to change blending behaviour only if, on paired per-item differences over 60 pairs:
the difference has a consistent sign (>=40/60), survives conditioning on triple count (C2), and
beats its null where one applies (C3). Otherwise the answer is "no detectable effect at n=60 on a
1.7B model", which is a publishable answer to Schapiro's question and the likely one.

Stage 2 (judge validity, paid) is only entered if Stage 1 shows a structural or semantic difference.
If Stage 1 is null, there is nothing for the judges to validate and no money is spent.

## Amendment, 2026-12-28, before any outcome statistic was computed

Pipeline diagnostics only, no outcome data seen. Two mechanical artifacts were found and fixed:

1. **Empty primers silently became the direct arm.** At MAXTOK_PRIMER=400, Qwen3's default
   reasoning consumed the whole budget and the primer came back empty, so the "primed" arm ran with
   empty guidance. Fixed: budget 1200, a minimum length check, 3 retries with fresh seeds, and an
   explicit `primer_generation_failed` record. A failed primer is never scored as primed.
2. **The token ceiling truncated the UNPRIMED arm preferentially.** The direct arm deliberates
   longer and hit the ceiling first. Measured on 6 pairs: at 1600 tokens direct parsed 1/6; at 3000,
   5/6; at 4500, 6/6 with 0 truncations. At the original budget the experiment would have reported a
   large, clean, paired and entirely false "priming improves validity" effect. MAXTOK_BLEND set to
   4500, and the truncation rate is now reported per arm as a precondition for any other result.

**Added measure, promoted from artifact to outcome:** reasoning length per arm (raw chars before
`strip_thinking`). "Priming shortens deliberation" is a real candidate finding, so it is measured
deliberately rather than leaking in through a parse-rate difference. Reported paired, like the rest.

## Amendment 2, 2026-12-28 ~20:05 AEDT, before any outcome statistic was computed

The owner supplied the paper PDF. It contains the prompts and entity table as TEXT (the arXiv HTML
had them only as images). Two things in the first run were therefore not Kombine:
1. The blend prompt was my paraphrase. The real Fig 11 is ~4x longer and itself tells the model to
   be original ("the generic space is UNCOMMON"). A primer competes with in-prompt creativity
   instructions, so the paraphrase would have overstated any priming effect. Now verbatim
   (src/fig11_blend_prompt.txt, extracted from the PDF, 6000 chars).
2. Entities were a 63-entity subset. Now all 283 from Table 5 (src/table5_entities.json).
The first run (84 rows) was stopped and moved, unscored, to results/discarded_paraphrase_prompt/.
Token budget re-checked on the verbatim prompt: 0/6 truncated in both arms at 4500.

## Amendment 3, 2026-12-28 ~20:12 AEDT, before any outcome statistic was computed

Item set changed to the paper's own blending items. Figure 4 (p9, read from the rendered page)
lists 19 entity pairs, and the text says every entity pair had at least one model obtain a valid
generic space "(see Figure 4)": strongly implied, not explicitly stated, to be the full item set.
All 38 entities are in Table 5 and every pair is cross-domain, consistent with their rule. Saved as
src/fig4_items.json. The random-pair run was stopped unscored (results/discarded_random_pairs/).
Credit: the other session on this project found Fig 4 and the leak below.

**Prompt leak.** Democracy + Banking (item 018) is the worked example inside the Fig 11 prompt
("liquid franchise"). Both arms are handed its answer. It is EXCLUDED from the primary analysis
and reported separately as a leak probe (does priming move a model off an answer it was given?).

**Revised sizes and decision rule.** 18 analysed items, k=8 samples per item per arm. Priming is
said to change a measure only if the paired per-item difference has the same sign on >=13/18
items (one-sided sign test p<0.05), survives the triple-count control, and beats its null where
one applies. n=18 is small: a null here means "no detectable effect", not "no effect".

**M3 originality** (paper p7: rho(g), mean cosine distance of g to its m=5 nearest generic spaces
among OTHER responses to the same item) was missing from metrics.py and is added before scoring,
computed within our own pooled arms. Never comparable to their numbers (different pool).

**Stage-1 numbers are not their task score.** The paper zeroes every dimension on artifacts that
fail utility (p8); that needs the G judge, which Stage 1 does not run.

## Correction to Amendment 3, 2026-12-28, before any outcome statistic

Fig 4's 19 items are probably NOT the full blending set. Every Utility value in their Table 10
lies on a 1/30 grid (e.g. 56.7 = 17/30, 6.7 = 2/30), which 19 single-sample items cannot produce.
So the full set is likely ~30 responses per model (30 items, or 15 items x 2), unreleased. Our 19
are genuine Kombine items, so the paired comparison stands, but the only permitted description is
"19 of Kombine's blending items, as shown in their Fig 4", never "the Kombine item set".

Judge aggregation (Stage 2 only): the paper says "aggregated by their mean" (txt line 1724) and
also "panel majority" (line 1744); Table 10's grid implies binary per-item G and V. Unresolved;
to be fixed before any Stage 2 spend, not now.

## Amendment 4, 2026-12-28 ~21:00 AEDT. Append-only from here; earlier text is not edited again.

### Corrections to the record
- **Timestamp edit disclosed.** Amendments 2 and 3 originally read "~20:30" and "~20:50". Those were
  my guesses, and the file mtimes show ~20:05 and ~20:12. I edited them in place. That edit is
  recorded here because a preregistration should be append-only.
- **Peek disclosed.** Amendments 2 and 3 say "before any outcome statistic was computed". That is
  not strictly true. The 6-item token-budget check on the verbatim prompt (random pairs, shared
  primer, a design since discarded) printed reasoning-length medians: direct 4671 vs primed 3770 raw
  chars. Reasoning length is a registered measure (Amendment 1). These were seen before k was
  raised to 8. The analysis set (Fig 4 items, per-response primers) was never generated at that
  point, so it is not contaminated, but the peek happened.

### Two design errors found before any analysis-set data existed
1. **Shared primer was unfaithful.** The CP paper uses one fresh primer per response ("64 primers
   are generated, each separately used as input for 1 response", quoted in
   scripts/eval_noveltybench.py). The shared-primer run is discarded unscored
   (results/discarded_shared_primer/). Primers are now one per response, sampled with the
   replication's G20b settings: T=1.0, top-p 1.0, top-k off, thinking OFF, 512 tokens.
2. **On Kombine's prompt, the primer model answers the task instead of advising.** Measured on 10
   Fig 4 items each, with the published primer template fed the full Fig 11 prompt:
   - untrained Qwen3-1.7B, thinking off: answered (wrote a JSON blend) in 10/10
   - untrained Qwen3-1.7B, thinking on: 9/10 (the 10th was empty)
   - trained CP primer cp_dev_s200 (replication's best), thinking off: 10/10
   Raw outputs were inspected by eye, not just regex-matched. Several reuse the prompt's own cyborg
   generic space. **This is a finding in itself:** applied verbatim at 1.7B, Creative Priming does
   not produce primers on Kombine, because the benchmark's strict output section overrides the
   primer instruction. Paper primers were 8B, so this result covers 1.7B only.

### Adapted method, labelled as a deviation
The primer model sees Fig 11 TRUNCATED before "Output requirements (strict):" (3784 of 6000
chars: task, definitions, examples, reward criteria). The response model still gets the full
verbatim prompt. On the same 10 items this yields advice in 10/10 for both primer models (0
answers). Every result is described as "CP with a task-only primer input", never as plain CP.

### Arms (same response model, Qwen3-1.7B, Kombine decoding, thinking on, 4500 tokens)
- `direct`: Fig 11 only.
- `cp_untrained`: primer from base Qwen3-1.7B.
- `cp_trained`: primer from cp_dev_s200 (the replication's best CP primer model).
Items: Fig 4's 19 (018 Democracy+Banking is the leak probe, n=1, reported as an anecdote). k=8.

### Primary measure, direction and threshold (fixes review points A and B)
**PRIMARY: M3 within-arm originality.** Per item and per arm: mean over that arm's 8 samples of
rho(g), the mean cosine distance (MiniLM) of g to its m=5 nearest generic spaces among the OTHER
samples of the SAME arm. This is the dispersion of the arm's own outputs, i.e. the convergence
that CP claims to escape. **Predicted direction: cp_trained > direct.** It counts as an effect only
if cp_trained - direct > 0 on >=13/18 items (one-sided sign test, p=0.048).
**Pre-specified secondary:** the same test for cp_untrained > direct.
**Everything else is EXPLORATORY** (M1 structural tags, M2 surprise, pooled M3, M4, reasoning
length, triple count). These are reported with sign counts and make no claim.
Precondition: truncation <=5% in every arm, and primer failures reported per arm.

### M4 (review point D)
Redefined as per item, within arm: the tau=2 multiple rate among pairs of samples in the same arm.
Paired across arms. Exploratory.

### Ownership
gen.py, the run, results/ and this file: this session. metrics.py and tests/: the other session
on this project, at the owner's instruction to collaborate.

## Amendment 5, 2026-12-28 ~20:45 AEDT, run in progress, no outcome scored

Scorer (commit f6cd81e, by the other session) reviewed: rho excludes self, m=5, primary and
secondary as registered, 27 synthetic checks pass including a null calibration (false-positive rate
0.040 and 0.043 against a nominal 0.048). Two rules it needed are ratified:
- **R1** An arm needs >=6 parsed samples on an item for rho (5 others). An item enters a comparison
  only if both of its arms qualify. Excluded items are listed with the reason, never dropped silently.
- **R2** If n != 18 after exclusions and ties, "13/18" is undefined. Fall back to an exact one-sided
  binomial p<0.05 on the non-tied items, labelled FALLBACK. Ties are dropped from n.

**Wording correction to Amendment 4.** "A finding in itself" overstates it. A model obeying the
strictest instructions embedded in the text it is handed is a known instruction-hierarchy /
indirect-injection failure mode, and a trained primer failing on a prompt shape absent from its
NoveltyBench-style training data is ordinary distribution shift. Correct description: **an
expected failure mode, measured at 1.7B on 10 items per condition.** It says nothing about CP at
the paper's scale. The CP paper's models are Qwen3-8B (source: results/RESULTS.md, citing its
Table 1, main.tex line 495).

**Evidence gap.** The 10/10 primer probes were not saved to disk. The counts rest on a regex plus a
by-eye read of 4 raw outputs. Rerun them after the main run (not during, to avoid slowing it) and
save them to results/primer_probe/: 10 items x {untrained thinking off, untrained thinking on,
trained} on the full prompt, plus both models on the task-only prompt.

**Manipulation check (reported, not a gate).** Per arm: share of ACCEPTED primers that contain
"cyborg" or "liquid franchise" (case-insensitive), i.e. that pass the prompt's own worked example
straight through. This cuts dispersion the same way the shared primer did. It is reported beside
the primary result, and a high share qualifies the interpretation.

Note: Paseo shows a third agent on this folder (Codex, idle). It has no role here and
owns no files.

## Amendment 6, 2026-12-28 ~20:55 AEDT. Run in progress; no outcome scored or read.

Responds to a design critique from the third agent on this folder (Codex, read-only).

**Stage-2 trigger, replacing the original "structural or semantic difference" wording.** Stage 2
(paid Fig 17 judge panel) is ELIGIBLE only if the registered PRIMARY passes (cp_trained > direct on
>=13/18, or the R2 fallback), or the registered SECONDARY passes. Nothing exploratory can trigger
it. Eligible is not approved: any Stage 2 spend still needs the owner's explicit approval.
**Stage-2 aggregation, fixed now.** Per artifact, each binary dimension (G = generic_ok,
V = coherent) is the MAJORITY of the three judges (2 of 3). This is consistent with Table 10's
1/30 grid, which implies binary per-item values. Ordinal Q (scope 1-3) is the MEDIAN of the three.
The paper's "mean" (txt line 1724) vs "panel majority" (line 1744) conflict is noted. This is our
operational rule, not a claim about theirs.

**Headline guard.** The primary measures DISPERSION of an arm's generic spaces. A pass may be
described only as "less convergent generic spaces under priming". It may NOT be described as
better, valid, useful or more creative blends. That needs Stage 2, and even then only on the
judged dimensions. A large dispersion win can be incoherent novelty.

**Equal-n sensitivity (robustness, registered now).** R1 lets arms enter with 6-8 parsed samples,
and rho's finite-sample bias depends on n. For each qualified item, subsample every arm in the
comparison to the smaller parsed n, recompute within-arm rho, and repeat 200 times (fixed seed
20261228). Take the per-item mean difference, then the sign count. Parsed n per arm and item is
reported. If the primary passes but the equal-n version does not reach the same threshold, the
result is reported as NOT ROBUST to unequal n.

**Causal contrast, stated plainly.** cp_trained vs direct changes two things at once: a primer is
present, and the primer comes from a trained checkpoint. It does NOT isolate RL training. The
training contrast is cp_trained vs cp_untrained (identical task-only input, decoding and budget).
It is reported as EXPLORATORY with sign counts, and no claim is attached.

**Checkpoint provenance.** cp_dev_s200 = the final step (200) of the replication's CP + deviation
run (the paper's main method). It was also the best of the evaluated checkpoints (s100, s175, s200)
on NoveltyBench compound metrics (results/RESULTS.md). Chosen before today, on NoveltyBench only.
No Kombine item or output informed it. Results are a selected-checkpoint transfer result, not an
estimate over trained checkpoints.

**Scope.** Results speak to these 18 non-leaked Fig 4 pairs, one 1.7B response model and one
trained checkpoint. Not Kombine's full blending set (likely ~30 per model, unreleased). A miss on
13/18 is not evidence of no effect or of equivalence.

**Manipulation check is one-sided evidence.** A low literal-match rate for "cyborg"/"liquid
franchise" does not show primers are independent of the prompt's examples, since paraphrased
inheritance is not caught. Descriptive only.

## Amendment 7, 2026-12-28 ~21:05 AEDT. Run in progress; no outcome scored or read.

From the Codex agent's second read-only review.

**Preconditions gate the verdict.** A primary or secondary sign-test pass counts as a registered pass
ONLY if every precondition holds (truncation <=5% in every arm involved, primer failures reported).
If a precondition fails, the result is reported as NOT VALID, whatever the sign count, and it
cannot make Stage 2 eligible.

**Stage-2 eligibility narrowed to the PRIMARY only** (supersedes Amendment 6's "primary or
secondary"). Two nominal 0.05 tests as an any-pass gate give a false-trigger rate near 0.09. The
secondary (cp_untrained > direct) is reported as a secondary result and makes no familywise claim.

**Length flag on the primary.** rho embeds the whole generic_space string, so longer or multi-clause
g can raise dispersion without more original schemas. Reported beside the primary: the paired
difference in generic_space length (chars) for the same contrast. If the primary passes AND the
treated arm's g is longer on >=13/18 items, the result is flagged "DISPERSION MAY BE LENGTH-DRIVEN"
and the headline must carry that flag.

**Named limitations (no new arm tonight).**
- No placebo-wrapper arm. The primed arms add both RESPONSE_TEMPLATE's wrapper text and the
  advice. trained vs direct cannot separate advice content from the wrapper. trained vs untrained
  holds the wrapper fixed.
- The primer sees the task-only prefix while the answerer sees the full Fig 11. Asymmetric by
  design, part of the labelled adaptation.
- Seeds use Python's salted hash() and are not stored in rows, so a resumed run would regenerate
  unfinished samples differently. **This run must not be resumed.** If it is interrupted, it
  restarts from scratch into a new file. Future runs should use a stable digest and store the seed.
- Arms are paired by item and sample index, not by common random numbers. This adds noise, not
  directional bias.

## Correction note, 2026-12-28 20:48 AEDT (clock-checked)

The headers of Amendments 5, 6 and 7 give "~20:45", "~20:55" and "~21:05". Those times were
estimated, not read from the clock, and 6 and 7 are later than the true time. All three were
written between about 20:40 and 20:47 AEDT (`date` read 20:47 right after Amendment 7). The headers
are left as written because this file is append-only. From now on every header is taken from `date`.

## Amendment 8, 2026-12-28 20:50 AEDT (from `date`). Run in progress; no outcome scored or read.

The scorer's synthetic tests (commit 4cde3c5, 54/54 pass, rerun by this session at 20:49) show the
Amendment 4 primary is BIASED when parsed n differs by arm. Under a true null with 6 vs 8 parsed
samples, it gives a false positive in 76/100 studies (the training contrast: 66/100). The equal-n
version gives 4/100, matching the nominal 0.048. Mechanism: with fewer samples, each response's 5
nearest neighbours come from a smaller pool, so they sit further away and rho rises.

**Decision.** The PRIMARY verdict (and the secondary's) is now the EQUAL-N version defined in
Amendment 6: both arms subsampled to the smaller parsed n per item, 200 reps, seed 20261228,
per-item mean difference, same >=13/18 one-sided rule (R2 fallback). When parsed n is equal on
every item, it is identical to the Amendment 4 test. The unadjusted version is still printed, as
descriptive only.

**Preconditions, ratified conservatively.** Stage 2 eligibility requires truncation <=5% in EVERY
arm, not only the primary's two arms.

**Length flag makes the primary uninterpretable as originality.** The tests show within-arm rho can
be won 18/18 by irrelevant padding alone (same idea plus ~74 chars). If the length flag fires, a
primary pass is reported as "dispersion difference, confounded with generic_space length". It makes
no claim about convergence of ideas, and Stage 2 eligibility is blocked.
The flag catches length, not equal-length irrelevant content. That gap is a named limitation.

## Amendment 9, 2026-12-28 20:53 AEDT (from `date`). Run in progress; no outcome or length scored or read.

**Length flag gets a magnitude condition.** As a bare sign rule it fires on any consistent increase.
In the scorer's test fixture, +0.6 chars (~1.6%) on every item turned a genuine dispersion effect
into CONFOUNDED. The flag now fires only if BOTH hold: (i) the treated arm's generic_space is longer
on >=13/18 items (the sign rule), AND (ii) the median per-item ratio of mean length (treated/direct)
is >=1.20. The 1.20 threshold is arbitrary but fixed now, before any length is seen. A smaller
consistent increase is printed as a length difference with no flag.

**Exploratory measures stay unadjusted for n.** Pooled M3 and the rest are printed as descriptive,
labelled "unadjusted for n". No equal-n versions; they carry no claim.

**DESIGN FROZEN** as of this amendment and scorer commit 95632c2 plus the Amendment 9 change. No
further amendment before scoring, except a correction of fact or a bug fix to code that has not
yet seen outcome data, and either would be stated as such.
