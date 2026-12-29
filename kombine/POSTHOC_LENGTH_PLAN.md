# Post-hoc exploratory length check (plan written and committed BEFORE computing)

Owner of this file: session bf0dff. Status: POST-HOC EXPLORATORY. Nothing here can change any
registered verdict (Amendments 4-9). Written after the frozen scorer reported:
PRIMARY confounded with length (median ratio 1.444, 17+/1-); SECONDARY registered EFFECT with
length confound weakened, not excluded (median ratio 1.207, length sign 12+/5-, p=0.072).

Question: does the within-arm M3 dispersion difference survive when generic_space length is
taken out, by two different routes?

Disclosure: before writing this plan I looked at the per-arm word counts of parsed generic_space
(min / p10 / median / max): direct 8 / 9 / 11 / 37; cp_untrained 4 / 7 / 11 / 37;
cp_trained 2 / 6 / 16 / 56. That informed the choice of W below. No rho, test or regression on
truncated or length-adjusted data had been computed when this was committed.

Items: the 18 registered items (leak item 018 excluded). Embedder: all-MiniLM-L6-v2, as registered.

## L1 Truncation (equalise length from above)
Cut every parsed generic_space, all arms, to its first W = 8 whitespace words (8 = the shortest
direct-arm description, so every direct response becomes exactly 8 words). Shorter responses stay
whole; their count per arm is reported, since they remain a length difference on the short side.
Re-embed, then run the registered equal-n test unchanged (200 reps, seed 20261228, items sorted,
control drawn first) for cp_trained - direct, cp_untrained - direct, cp_trained - cp_untrained.
"Survives" = >= 13/18 positive (the registered bar).
Known bias: if a primed arm puts its distinctive content after word 8, truncation removes it, so
a failure here is ambiguous (length OR lost content); a pass is the more informative outcome.

## L4 Regression (adjust for length)
Per-response within-arm rho on the original full-text embeddings. OLS:
rho ~ item fixed effects + arm dummies (cp_untrained, cp_trained; direct = reference) + log(words).
Also fit without log(words), to show how much the arm coefficients move.
95% CI by item-cluster bootstrap: resample the 18 items with replacement, 2000 reps, seed 20261228,
each draw its own fixed effect. "Survives" = CI for the arm coefficient excludes 0.
Report the log(words) coefficient and its CI as the mechanism check (does length raise rho).
Known limits: responses on an item are not independent (hence the cluster bootstrap); within-arm
rho has a small n bias on the 4 items with one fewer parsed sample.

## Reproduction check
The equal-n test on the original embeddings must reproduce the registered numbers exactly
(PRIMARY +0.2059 17+/1-, SECONDARY +0.0881 15+/3-). If not, stop and report.

## Interpretation, fixed now, per comparison
- L1 survives AND L4 CI excludes 0: "dispersion difference not explained by generic_space length,
  by two routes". Still MiniLM only, one 1.7B model; still says nothing about better blends.
- Both fail: "consistent with length explaining the dispersion difference".
- Split: "ambiguous".
