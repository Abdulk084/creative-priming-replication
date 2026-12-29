# Stage 2 results: are primed Kombine blends judged better? (OWNER-DIRECTED, EXPLORATORY, NOT PREREG-ELIGIBLE)

Written 2026-12-29 by the Paseo agent dbf40402 (pid 41060). Plan: PLAN.md (99c1a54, with corrections 948136c to d4b4d39), fixed before any judgment was read. Data: 216 Exp 1 artifacts (4 per item and arm), each judged by Claude Haiku 4.5, Sonnet 5.5 and Opus 5.5 on the paper's Fig 17 prompt, blind to arm.

## Verification
- judgments.jsonl: 648/648, 0 failed pairs after fill.py. sha1 752a50ba, committed (e743c9a) before aggregation.
- Frozen aggregate.py (6a0410eb), run unmodified. Output: aggregate_output.txt, sha1 d522cce9 (467498c).
- Independent recompute by the Desktop session, from PLAN.md, not this code: all rates, contrasts and sign counts match.

## Results
| arm | G (real shared schema) | V (coherent) | VALID (G and V) | mean scope Q |
|---|---|---|---|---|
| direct | 0.167 | 0.611 | 0.139 | 1.58 |
| cp_untrained | 0.069 | 0.458 | 0.056 | 1.40 |
| cp_trained | 0.056 | 0.208 | 0.042 | 1.12 |

- **PRIMARY** (exploratory label), VALID, cp_untrained - direct: mean -0.083, 2+/7-/9 ties, two-sided p=0.18. **NO DETECTABLE DIFFERENCE.** This null is weak: VALID sits at the floor in every arm (driven by G), so half the items tie.
- **SECONDARY** (descriptive), VALID, cp_trained - direct: mean -0.097, 2+/7-/9, p=0.18.

## Exploratory, no verdict (about 12 contrasts reported; none registered)
- **Coherence drop, judge-dependent.** Panel V, cp_trained - direct: -0.403, 0+/16-/2. It is also below cp_untrained (1+/11-/6, p=0.006), so it is specific to the trained primer, not to priming as such. Per judge:
  - Sonnet 5.5: -0.347, 0+/13-/5, p=0.0002;
  - Opus 5.5: -0.417, 0+/16-/2, p<0.0001;
  - **Haiku 4.5 (the paper's own judge): -0.125, 4+/10-/4, p=0.18, not detected.**
  Agreement on coherent is low: Haiku vs the others 0.52-0.57, against chance levels of 0.43-0.45. So: "the two stronger Claude judges rate trained-primer blends much less coherent; the paper's own judge shows a smaller, non-significant drop." The p<0.0001 would survive any multiplicity correction, but it stays exploratory.
- **Not explained by length.** The pooled length terciles in aggregate_output.txt cannot show this, because cp_trained is both the longest arm and the worst, so the terciles mostly sort arms. A within-arm check (post hoc, both sessions computed it independently) splits each arm at its own median generic-space length. Coherent rate, short vs long: direct 0.611 vs 0.611; cp_trained 0.205 vs 0.212; cp_untrained 0.632 vs 0.265 (the only arm with a length gradient). The Desktop session's LPM, V ~ arm + log(words) + n_triples + item FE, gives a trained coefficient of -0.403 without length, -0.381 with log(words), and -0.419 with triples.
- Scope Q follows V: trained - direct -0.458, 1+/15-/2.

## Reading (interpretation, not a registered claim)
In Exp 1, the trained primer gave the largest dispersion gain. On the same blends, two of three Claude judges rate it far less coherent, and the paper's own judge shows a smaller drop that is not significant (-0.125, 4+/10-, p=0.18). So the dispersion gain may be partly incoherence. "Primed blends are better" is not supported. "Primed blends are worse" is supported only for coherence, by the stronger judges, and only as an exploratory observation. Exp 3 (frozen 02aaedd, before this file's data was read) is the confirmatory test.

## Deviations and scope
- The panel is all Claude via claude -p, inside the Claude Code harness; the paper used Haiku 4.5, gpt-o3 and GPT-5.4 via bare API calls.
- 4 artifacts per cell; the contrast was selected from Exp 1 (not independent).
- One 1.7B model, 18 Fig 4 items. No Table 7 comparison.
