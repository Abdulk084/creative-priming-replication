# Exp 3 results: does the trained Creative Priming package help on Kombine? Registered verdict: TRADE-OFF

Written 2026-12-29 ~09:40 AEDT by the Paseo agent dbf40402 (pid 41060). Design: PROPOSAL.md, frozen at 02aaedd, with A1/N1/C1 added before any Exp 3 data existed. It was frozen before Exp 3 generation and judging, and before the Stage 2 judgments were read. Earlier experiments' data did exist, and one metric was chosen from them (see Disclosures).

## Verification
- gen3.jsonl: 288 rows, sha1 c355d625 (8383dd3). judgments3.jsonl: 849/849, 0 failures, sha1 fcbedf2d (488fdcb). Both were pinned before scoring.
- score3.py 346f5f61, run unmodified with --k 8; the frozen score was independently recomputed by a second session, byte-identical (41 lines, sha1 1eff5bc7). This is one generation and judgment dataset, recomputed, not replicated (results/score3_dbf40402.txt and score3_output.txt).

## Preconditions: pass
Truncation 0% in both arms, primer failures 0, every item meets the min-parsed rule. Parse failures: direct 1/144, cp_trained 4/144. These count as NOT VALID under ITT.

## E2, originality proxy: PASS
M3 dispersion of 8-word generic-space prefixes, cp_trained - direct, equal-n: 18+/0- (n=18), mean +0.244, one-sided p<0.0001. Full-text M3: 18+/0-, +0.202. The length flag is met (median ratio 1.46).

## E1, validity (Fig 17 panel, majority G and V; ITT primary)
- VALID: **direct 12/144 (8.3%), cp_trained 1/144 (0.7%)**. Judged rows only (secondary): 12/143 vs 1/140.
- Per item: mean -0.076, sign 0+/6-/12 ties, exact sign-flip p=0.031. The detection rests on 6 of 6 non-tied items, which is the smallest p possible with 6 (2/64).
- Non-inferiority not shown. Harm is not bounded within 10 points: the 90% lower bounds are -0.139 (item bootstrap) and -0.118 (Jeffreys-smoothed). The point estimate is -7.6 points (upper bounds -0.028 / -0.014), so harm is also not shown to exceed 10 points.
- Both arms are near the floor; 12/18 items tie. In relative terms the trained arm keeps about 1/12 of control's VALID rate.
- Every sensitivity agrees: incomplete-as-invalid, parsed-only, paired t [-0.140, -0.013], within-cell (descriptive), and the length LPM arm coefficient -0.079 [-0.149, -0.027]. No LENGTH-SENSITIVE label applies.

## Verdict
**TRADE-OFF**, operationally: M3 dispersion of 8-word generic-space prefixes is up, and Fig 17-panel validity is down. It does NOT show broader creativity, or "worse blends" in general. Nor does it show that the primer text alone, or RL training, caused either effect: the estimand is the full CP package (R15).

## Descriptives (no verdict)
- Per judge, VALID by own G and V: Haiku 4.5 (the paper's judge) 0.350 vs 0.121, 2+/11-/5, p=0.0015; Sonnet 5.5 0.091 vs 0.021, p=0.22; Opus 5.5 0.070 vs 0.000, p=0.06. Within each metric the judge ranking is the same in both runs. Haiku shows the largest VALID gap (it passes far more blends, so it has more room to fall). The largest coherence drops come from Opus, then Sonnet, then Haiku. Exp 3 per-judge coherent, cp_trained - direct (judged rows, post hoc; recomputed by both sessions): Haiku -0.226 (1+/16-), Sonnet -0.255 (1+/14-), Opus -0.298 (1+/17-). The Desktop session's pinned coherence prediction (entry 38, Haiku smallest) held; its entry 41 had mis-graded it on VALID (corrected in entry 42). In Exp 3 all three judges detect the coherence drop, unlike Stage 2's Haiku.
- Coinages (R4): direct 0/143, cp_trained 5/140.
- VALID among exact cyborg copies: direct 2/12, trained 0/4.

## Post hoc, after the verdict (Desktop session, exp3/posthoc/, b06f5d1 and bc8afba; descriptive, changes nothing)
- E2 does not rest on cp_trained's 17 generic spaces under 8 words. Dropping them gives 17+/0- (+0.235); a 5-word prefix gives 17+/1- (+0.251).
- Those short texts are jargon titles placed in the generic-space slot (e.g. "Dynamic Harmonic Resonance"), not shared schemas.
- G/V split, ITT majority: generic_ok 12.5% vs 1.4% (1+/9-, p=0.02); coherent 48.6% vs 16.0% (0+/16-/2). This reproduces Stage 2's exploratory coherence drop on fresh generations. It is still unregistered.

## Disclosures
- The 8-word prefix metric was chosen after seeing Exp 1 (its post-hoc L1). Exp 3 registers it, and it is tested on fresh generations, but the choice was not blind to earlier data.
- k-window chronology: judging launched about 35 s before the stated 08:10 close (correspondence 35). No owner choice arrived, so k=8 was the default.
- Exp 1 samples are not seed-reproducible (R12). Exp 3 samples are: SHA-256 seeds, salt "exp3-20261229", recorded per row.
- Panel: all Claude via claude -p, inside the Claude Code harness. The paper used Haiku 4.5, gpt-o3 and GPT-5.4 via bare API calls.

## Scope
One 1.7B response model, the 18 Fig 4 items (fresh samples, no item generalisation), an all-Claude panel, the full CP package. Prior-art status for the question: PARTIALLY SEARCHED; no novelty claim.
