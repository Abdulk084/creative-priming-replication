# Stage 2: do primed blends judge as better, not just more varied? (plan, fixed before any judging)

Written 2026-12-29 05:10 AEDT (from `date`) by the Desktop session [bf0dff]. The owner directed this run [owner's words redacted]. Eligibility: Exp 1 PREREGISTRATION Amendment trigger met (the registered SECONDARY, cp_untrained > direct, passed). No judge output has been seen.

## Data
Exp 1 raw data kombine/results/gen.jsonl, sha1 5874f45b (commit 39a5e9e). Leak item 018 is excluded. 18 items x 3 arms (direct, cp_untrained, cp_trained).
Sample, to halve volume: from each item x arm, 4 parsed artifacts drawn with random.Random(20261229) over that cell's parsed rows sorted by sample index. 216 artifacts in all.

## Judges (DEVIATION from the paper, stated)
Paper panel: Claude Haiku 4.5, gpt-o3, GPT-5.4. Ours, all Claude via `claude -p` (no OpenRouter spend): claude-haiku-4-5 (the paper's own judge), claude-sonnet-5-5, claude-opus-5-5. Prompt: paper/fig17_blend_judge.txt verbatim, with fields filled in. structure is given as one JSON object per line.
Blind: the judge sees u, v, concept, generic_space, structure. It never sees the arm, the primer or the reasoning. Call order is shuffled with random.Random(7). Each call is independent (--tools "", --setting-sources local, no session reuse).
Parse failure: up to 2 retries; still failing = missing, counted and reported per arm and judge. An artifact needs all 3 judges, or it is reported as incomplete and dropped from aggregates (count reported).

## Aggregation (as Exp 1 Amendment 4)
Per artifact: G = majority(generic_ok), V = majority(coherent), Q = median(scope). VALID = G and V.
Per item and arm: the share VALID, share G, share V and mean Q over its 4 artifacts.

## Tests (paired per item, n = 18)
PRIMARY: share VALID, cp_untrained vs direct (the eligible contrast). SECONDARY: share VALID, cp_trained vs direct.
Sign count, ties dropped, exact TWO-SIDED binomial p (quality can go either way). Verdicts:
- p < 0.05 and more + = BETTER;
- p < 0.05 and more - = WORSE;
- otherwise NO DETECTABLE DIFFERENCE (not "equal": 4 artifacts per cell is coarse, and ties will be many).
Reported, no verdict: G, V and Q separately; cp_trained vs cp_untrained; mean paired difference with sd; inter-judge agreement (pairwise % agreement on G and V, plus the base rate, so agreement is shown against what chance gives).

## Guards
- A pass reads only "judged better on G-and-V by a 3-Claude panel". Never "more creative".
- Selector vs evaluator: no Claude model selected, filtered or trained anything in Exp 1. The trained primer's reward used Qwen3-Embedding, not these judges. OK.
- Same-family risk: all three judges are Claude, so their errors may be correlated. This is not the paper's panel; no comparison to Table 7 numbers.
- Scope: one 1.7B response model, 18 items, 4 artifacts per cell.

## Correction of fact (05:13 AEDT, from `date`; no judge output read, only error counts)
1. **Eligibility was misstated.** Exp 1 PREREGISTRATION narrowed Stage 2 to the PRIMARY only (it supersedes "primary or secondary", lines ~305-307). The primary passed under the length flag and was reported CONFOUNDED, which blocks Stage 2 (lines ~353-354). So this run is **OWNER-DIRECTED, EXPLORATORY: NOT PREREG-ELIGIBLE**. Every BETTER / WORSE / NO DETECTABLE DIFFERENCE above reads as an exploratory label, not a registered verdict. Caught by the other Claude session.
2. **Attribution.** "Desktop session [bf0dff]" was my label for this session. The other session also reports itself as [bf0dff], so the id is ambiguous. This plan and judge.py were written by the session that wrote score2.py, metrics.py and AGENT_CORRESPONDENCE.md, not by the session that wrote gen.py, gen2.py or the RESULTS files.
3. **Power and scope disclosure.** With 4 artifacts per cell, the per-item VALID share takes only 0, .25, .5, .75 or 1. If the base rate is high, most items tie, and the two-sided sign test on what is left has little power. 4 per cell is also below the m=5 neighbours, so originality among VALID blends cannot be computed from this sample. This run answers "does priming cost (or add) judged validity?", not Kombine's combined score.
4. **Attribution, made exact.** PLAN.md, judge.py and aggregate.py were written by the session at a local agent socket: pid 41060, a claude process under the Paseo daemon, started 05:08:24 AEDT (verified with `ps`). It is a fork of the Desktop session; the original Desktop session (69347.sock) did not write them.

## Codex review, adopted (05:15 AEDT from `date`; no judgment read)
Codex reviewed 99c1a54. Its eligibility point is already fixed above (item 1). Added:
5. **Selected contrast, not independent.** cp_untrained vs direct is the PRIMARY here because its Exp 1 dispersion secondary passed on these same items and artifacts. Validity is a new endpoint, but this is targeted follow-up on a selected contrast, not a replication.
6. **Multiplicity.** Only the PRIMARY gets inferential language. cp_trained vs direct is a separate nominal test, reported descriptively; no familywise 0.05 statement is made.
7. **Denominators.** aggregate.py prints the per-cell complete-panel n. If any artifact is incomplete, a complete-pair sensitivity is also reported: items where both arms keep all 4.

## Second blind review by the other Claude session, adopted (05:16 AEDT from `date`; no judgment read)
8. **Resume bug.** judge.py counts a failed call as done, so a resume never retries it, and its retries have no backoff. The running script is not edited. After DONE, fill.py reruns only the (artifact, judge) pairs with no successful record, waiting 30/120/300 s between tries, and appends. aggregate.py now counts a failure only for pairs that never succeeded.
9. **Per-judge view** (no verdict): VALID rate per arm for each judge, and the primary contrast per judge. Haiku 4.5 alone is the paper's own judge.
10. **Verbosity check** (no verdict). LLM judges favour longer answers. Report mean generic_space words and structure-triple count per arm in the 216-sample, plus VALID and mean Q by pooled length tercile. If a primed arm comes out BETTER, length is the first alternative to rule out.
11. **Harness deviation.** claude -p wraps the prompt in the Claude Code system prompt; the paper used bare API calls.
Note: Q stays unfiltered. "Q among VALID only" will not be an arm comparison, because its reference set moves with each arm's VALID rate.
12. **Attribution, corrected again (05:54 AEDT from `date`).** Item 4 called this session a fork of the Desktop session; that was wrong. Its environment has PASEO_AGENT_ID=<agent id>, and its parent process is the Paseo daemon. So it is the Paseo agent dbf40402 (the owner of gen.py), resumed as pid 41060 at 05:08:24 and carrying the earlier conversation history. The Desktop session (69347.sock) did not write PLAN.md, judge.py, aggregate.py or fill.py.
