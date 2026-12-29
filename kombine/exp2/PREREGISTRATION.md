# Experiment 2 preregistration: how much within-model convergence on Kombine comes from its worked example?

Written 2026-12-28 23:41 AEDT (from `date`), BEFORE any Experiment 2 data exists. Append-only.
Parent: ../PREREGISTRATION.md and ../RESULTS.md (Experiment 1). Prompted by an Experiment 1 post-hoc
observation: with no primer, Qwen3-1.7B returned Fig 11's worked-example generic space verbatim in
18/143 responses (12.6%, 9 of 18 items).

## Prior art (prior-art-first): PARTIALLY SEARCHED, 2 searches, by the Desktop session
That worked examples cause fixation and copying is established in human design research (Jansson
and Smith 1991) and has been studied for generative AI (arXiv 2502.05870; arXiv 2602.20408). The
general claim "examples cause convergence" is NOT ours. The only question asked here is a
MEASUREMENT OF THIS BENCHMARK: how much of the within-model convergence measured with Kombine's
own blending prompt is attributable to its worked example, for one 1.7B model. No gap is claimed.

## Arms (no primer in any arm; response model, decoding and budget identical to Exp 1 direct)
The Fig 11 prompt contains TWO worked examples, in 7 places: "liquid franchise" (democracy +
banking) in lines 2, 8 and 19; "cyborg" (organism + machine) in lines 3, 4, 7 and 22. Line 22 is
also the format example.
- `original`: Fig 11 verbatim (6000 chars).
- `no_example`: every example passage removed, and line 22 replaced by a content-free schema with
  the same keys (4486 chars). Everything else verbatim.
- `swapped`: both examples replaced in all 7 places by matched blends, "seed library" (library +
  seed bank) and "houseboat" (house + boat), with the same sentence structure (5945 chars). This
  controls for prompt length and structure, and separates "any example anchors" from "this example
  anchors". No swap entity appears in any item.
Files: exp2/prompt_{original,no_example,swapped}.txt, built by asserted single replacements.
Items: the 18 non-leak Fig 4 items (exp2/items18.json). 018 excluded in every arm. k=8.
Arms are interleaved per item and sample, in one run at one commit, fresh; Exp 1 data is not reused.
Seeds come from a stable SHA-256 digest of (item, arm, sample) and are stored in every row, which
fixes the Exp 1 salted-hash limitation, so a resume is reproducible.

## Copy definition, fixed now, string-based (NEVER MiniLM, which also scores dispersion)
normalise(s) = lowercase, strip, drop a trailing period, collapse whitespace.
- EXACT copy of example E: normalise(g) == normalise(E's generic space).
- CONTAINS copy: normalise(g) contains E's key phrase.
  cyborg E: "a functional system whose parts can fail and be replaced"; key phrase "parts can fail and be replaced".
  houseboat E: "a sealed enclosure that keeps what is inside dry"; key phrase "keeps what is inside dry".
Every arm is scored for copies of BOTH examples.

## PRIMARY (one test)
Within-arm M3 dispersion (rho, m=5, MiniLM, EQUAL-N as in Exp 1 Amendment 8: subsample to the smaller
parsed n per item, 200 reps, seed 20261228). **Prediction: no_example > original.** Effect only if
>=13/18 items positive (one-sided p=0.048), with Exp 1 R1/R2 (>=6 parsed per arm, exact-binomial
fallback). Preconditions: truncation <=5% in every arm. Length flag as Exp 1 Amendment 9 (sign rule
AND median length ratio >=1.20 -> CONFOUNDED).

## KEY SECONDARY, "copies follow the example shown" (descriptive plus one sign test)
Report EXACT and CONTAINS copy counts of each example in each arm, and the number of items with >=1
copy. Sign test across items on the per-item EXACT cyborg-copy count, original > no_example, ties
dropped, exact one-sided binomial p<0.05.
Sharp prediction: cyborg copies appear in original and are ~0 elsewhere; houseboat copies appear
ONLY in swapped. If swapped copies houseboat at a rate similar to original's cyborg rate, the
anchoring follows the example shown, not something specific to the cyborg.

## EXPLORATORY (sign counts only, no claim)
swapped vs original dispersion; swapped vs no_example dispersion; distinct two-word openings of g per
arm; coinage count (opens with a Capitalised name + colon/paren, or contains an (ACRONYM)); parse
failures per arm (removing line 22's concrete example may raise them); reasoning length.

## Scope
One 1.7B model, 18 items, one swap example. Says nothing about Kombine's 35 models or Table 7
without running those models, which would need spend and is the owner's call. A null does not show
the example is harmless.

## Amendment 1, 2026-12-28 23:44 AEDT (from `date`). Before any Exp 2 data was scored.
From the Desktop session's review. The first launch (23:43) wrote 3 rows and was stopped. Those rows
were deleted unscored, and the run restarts fresh at this amendment's commit.

**Swap example made as abstract as the cyborg (Flaw 2).** The cyborg's generic space ("a functional
system whose parts can fail and be replaced") is nearly topic-free and fits most items. The
houseboat's original g ("a sealed enclosure that keeps what is inside dry") was physical and fitted
almost none, so a lower houseboat copy rate would have been uninterpretable. The houseboat's g is now
**"a structure that keeps its form while its surroundings change"** (2 places: line 7 and the line 22
format example). Key phrase for CONTAINS: "keeps its form while its surroundings change". The rest
of the swap text is unchanged. Residual caveat: fit can still differ. A similar copy rate means
anchoring follows the example shown, and a LOWER houseboat rate remains AMBIGUOUS (specificity of
the cyborg vs poorer fit).

**Placeholder copies (Flaw 1).** no_example's format line shows a placeholder generic space. A copy of
it counts as a "copy of the shown format example", symmetric with cyborg copies in original. It STAYS
in the PRIMARY (excluding it would favour the prediction) and is counted in the KEY SECONDARY. String
rule: normalise(g) == "<one phrase naming the shared schema>", OR contains "naming the shared
schema", OR starts with "<". Scored in every arm.

**Scorer rules ratified (Desktop session):**
R3 normalisation exactly as written above. No quote stripping; CONTAINS catches quoted variants.
R4 coinage = ^[A-Z][\w-]*(\s+[A-Z][\w-]*)*\s*[:(] on the raw g, OR contains \([A-Z]{2,}\).
R5 reasoning length = raw_len - len(raw) (characters of thinking).
R6 Exp 1's R1/R2 apply per comparison, including the exploratory ones. 018 is absent by construction.

## Amendment 2, 2026-12-28 23:45 AEDT (from `date`). Interpretation rules only; no design change. No data scored.
From the Codex agent's read-only review (of db85b0e; Amendment 1 doesn't affect these points).

1. **Estimand of the PRIMARY = removing the whole example package.** no_example is 25.2% shorter than
   original (4486 vs 6000 chars) and drops both examples plus the concrete format demonstration. A
   primary pass may be described ONLY as "removing the worked-example package increased within-arm
   dispersion". It may not be described as "semantic examples cause convergence". The output-length
   flag does not control INPUT prompt length.
2. **Two examples, bundled.** The primary cannot be attributed to the cyborg specifically, nor
   separated from the liquid franchise or the format example. The cyborg-copy secondary is a narrow
   mechanism probe only.
3. **All three contrasts are reported as a diagnostic pattern** (original vs no_example, original vs
   swapped, swapped vs no_example). Only the primary is confirmatory. original vs swapped is the
   length-controlled probe of example identity. It is EXPLORATORY and cannot confirm the primary;
   any suggestive pattern becomes a separately preregistered test.
4. **The copy secondary cannot rescue a null primary.** Both are nominal one-sided tests, so no
   familywise claim is made. Raw per-item copy counts are reported in full, since counts may be
   sparse and driven by a few items.
5. **One swap pair is a concrete-content control**, not a sample of "any example". No general law
   about worked examples follows from it.
6. **Power.** 18 figure-selected items, one 1.7B model, k=8, m=5 (each response's neighbours drawn
   from 7 others). A null means the manipulation did not cross the threshold on this slice, nothing
   more.

## DESIGN FROZEN, 2026-12-28 23:47 AEDT (from `date`)
Scorer: exp2/score2.py at commit f443be4 (shasum a1e83cda...), tests passing (43/43 by the
Desktop session, rerun and passing in this session). It imports the frozen ../src/metrics.py
unchanged. Output prints copies of all three examples in every arm, plus "copy of the SHOWN example"
per arm. No further change before scoring, except a stated factual correction or a bug fix to code
that has not seen outcome data.
