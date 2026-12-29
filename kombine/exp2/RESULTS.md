# Experiment 2 results: does Kombine's in-prompt worked example drive convergence?

Written 2026-12-29 02:27 AEDT. Design: exp2/PREREGISTRATION.md, frozen at scorer f443be4. Data: exp2/results/gen2.jsonl,
432 rows, 23:44 to 02:24 AEDT, fresh, never resumed. One 1.7B model (Qwen3-1.7B), 18 items, k=8, no primers.

## Verification (three routes agree)
1. Frozen score2.py, run by this session: results/score2_dbf40402.txt (78 lines, shasum 5c685d1b...).
2. The same, run by the Desktop session: byte-identical stdout.
3. From-scratch recompute by the Codex agent (no project scorer): primary 12+/6-, mean +0.06696,
   p=0.11894. Copy counts identical in every arm.

## Preconditions: pass
Truncation 0% in all arms. Parsed: original 140/144, no_example 143/144, swapped 144/144.

## Registered results
| Test | Result | Verdict |
|---|---|---|
| PRIMARY: within-arm dispersion, no_example > original (equal-n) | 12+/6- (n=18), mean +0.067, p=0.119 | **NO DETECTABLE EFFECT** (one short of 13) |
| KEY SECONDARY: exact cyborg copies, original > no_example | 7+/0-/11 ties, p=0.0078 | **p < 0.05** |

Copies of the SHOWN format example: original 15/140 (10.7%, 7 items); no_example 0/143 (the
placeholder was never copied); swapped 2/144 (1.4%, 2 items). Cyborg copies outside original: 0.
The Exp 1 direct arm copied the cyborg 12.6%, so the copy rate replicates across two fresh runs.
Per Amendment 1, the lower houseboat rate is AMBIGUOUS: cyborg-specific stickiness, or poorer fit.

Plain meaning. The worked example makes the model copy it verbatim. Removing the example package
did not produce a detectable rise in within-arm generic-space dispersion at this sample size. Per
Amendment 2, the primary's estimand is removal of the whole example package, not semantic anchoring.

## Pre-declared descriptives (no claim)
Distinct two-word openings of generic_space: original 11/140, **no_example 81/143**, swapped 9/144.
Most common: original "a system" 72; no_example "a system" 10; **swapped "a structure" 75**. The swap
example's generic space begins "a structure that keeps its form...", and about half the swapped
arm's openings adopt it. Phrasing follows the example shown, while MiniLM dispersion barely moves.
Coinages 0 in all arms. Reasoning length: no clear difference (8+/10-, 11+/7-).

## Exploratory (no claim)
- swapped vs original dispersion 10+/8-, swapped vs no_example 7+/11- (length flag met).
- no_example's frequent openings "both involve"/"both are" echo the prompt's own example of a VACUOUS
  schema ("both involve change"). Removing the examples may cost utility. Only the Fig 17 judge could
  say.

## Reading Experiments 1 and 2 together (interpretation, not a registered claim)
The benchmark's own worked example anchors a small model's WORDING strongly (verbatim copies and
shared openings) and its measured idea-dispersion weakly or not detectably. In Exp 1, primers cut the
verbatim copying (12.6% -> 2-4%), and the primer dispersion gain survived removing the copies. So
priming's effect in Exp 1 is not only "stopped copying the example".

## Scope
One 1.7B model, 18 figure-selected items, one swap pair. Nothing about Kombine's 35 models or their
Table 7.

## Interpretation addenda (2026-12-29 02:27 AEDT, from the Desktop session's review; these govern the wording above)
1. **Headline, power-aware.** "Removing the worked examples produced no detectable change in
   within-arm dispersion (12/18 items, p=0.12, one short of the 13/18 rule; mean +0.067, so a small
   effect is not excluded). The examples do cause verbatim copying: 15/140 exact cyborg copies with
   the example shown vs 0/143 without (7/7 items, p=0.0078)." The mean is about a third of Exp 1's
   trained-primer +0.206, and the 13/18 rule was sized for effects of that size. Never write
   "examples do not affect dispersion".
2. **Link to Exp 1.** This weakens, but does not exclude, the reading that Exp 1's CP gain came from
   escaping the example. 10.7% here vs 12.6% in Exp 1 direct is "consistent with": two separate
   runs, not a paired comparison.
3. **Length direction.** The flag only tests for the treated arm being LONGER. Here no_example's
   generic spaces are SHORTER (3+/15-, ratio 0.693), which the rule does not test. Exp 1's post-hoc
   regression found longer = less dispersed, so shorter strings would, if anything, add to
   no_example's +0.067. That link is across setups and post hoc. It cannot turn NO DETECTABLE EFFECT
   into an effect.
4. **Openings are exploratory, no claim.** MiniLM only evaluated here (it selected and filtered
   nothing), so the wording vs dispersion gap is not a selector-evaluator artefact. It may mean the
   metric tracks meaning more than phrasing, or that there are too few items. Both are untested.
Minor: parse failures 4/1/0 are too few to read. swapped vs original is flat (10+/8-, mean -0.002).
Stage 2: judging the "both involve/are" schemas would be NEW SPEND and needs fresh owner approval.
A string count of them is free but post hoc, and must be labelled so.

## Candidate next question (2026-12-29 02:30 AEDT). POST-HOC, hypothesis-generating; changes no verdict.
From the Codex agent's raw-output pass. The shown example may anchor the CATEGORY used to name the
schema (its head noun or frame) more than it narrows meaning within that category. Evidence is
wording counts only: original "a system" 72/140; swapped "a structure" 75/144, the houseboat
example's head noun, with near-variants such as "a structure that maintains its form while
adapting to different environments" that the literal copy counter misses; no_example 81 distinct
openings, "a system" only 10/143. This would explain a flat M3 alongside strong frame inheritance.
no_example's "both involve"/"both are" openings (8 each) may be a fallback pull toward the prompt's
own vacuous-schema wording.
Framing: examples as "search-basin setters", not only copying magnets.
Candidate test: with prompt length and format held fixed, do examples steer the TYPE of abstraction
(system / structure / process / relational frame) while having a different effect on within-type
semantic diversity and on blinded generic-space utility? It would need independently defined and
coded categories (not chosen by looking at these outputs), plus a judge or human validity check.
**Prior-art status: UNSEARCHED.** No gap is claimed. Related known territory: design fixation and
example anchoring (Jansson and Smith 1991; arXiv 2502.05870; 2602.20408). The search comes first,
before this is framed as a question.
