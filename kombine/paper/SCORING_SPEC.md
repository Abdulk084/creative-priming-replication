# KOMBINE blending: scoring specification (from arXiv 2509.21043v6)

Source: `kombine.txt` (plain-text extraction of the PDF). Line numbers are into that file.
PDF extraction mangles some formulas (fractions and sums are split across lines); the
reconstructed formula is given next to the raw quote. "UNSTATED" means the paper does not say.
"INFERRED" means derived by me from the reported numbers, not stated by the paper.

## 0. Shared preliminaries (apply to blending)

- Embedding and distance, L344-346: "we define a text embedding function ϕ and let dϕcos : C × C → [0, 1]
  denote its induced cosine distance measure."
- Embedding model, footnote 3, L386-389: "By default, we use all-MiniLM-L6-v2 (Reimers and Gurevych, 2019)
  for ϕ, but Section H reports robustness across varying embedding models. Moreover, originality uses
  m = 5 nearest neighbors." Robustness encoders (L1966-1967): bge-small-en-v1.5, multilingual-e5-small.
- Range: stated as [0, 1]. Raw cosine distance 1 - cos lies in [0, 2]; whether they clip, rescale, or
  rely on MiniLM similarities being non-negative is UNSTATED.
- Normalisation of embeddings, pooling, prefixes (e.g. E5 "query:") : UNSTATED.
- Response format (Figure 11, L1488-1492): JSON with keys "concept", "generic_space", "structure";
  structure is a list of {"triple": [head, relationship, tail], "from": TAG}, TAG in {"u","v","uv","emergent"}.
- Items: 30 blending items per model is INFERRED (every Utility value in Table 10 is a multiple of 1/30;
  2,070 inventions over 35 models and 2 tasks is close to 35*30*2 = 2,100). Item count UNSTATED.
- Entity pairs (L1214-1216): "the entity input pairs for each of the three tasks consists of pairs from
  different domains." Pool of 283 entities in 21 domains (L1211). Whether the same pairs are used for every
  model: implied by "the same item" across models (L348, L436) but the pairing procedure is not otherwise given.
- Sampling: T = 0.9, top-p and top-k disabled, reasoning at default (L477-478). Samples per item: one is
  implied ("Produce exactly ONE blend", L1480) but number of generations per item is UNSTATED.

## 1. Blending scoring dimensions (Section 3.3, L426-440)

Definition of the artifact, L428-432: "a blend a = (g, c′ ) consists of a generic space g that both inputs
instantiate and a blended space describing an invented concept c′ := Mu [Φu ] ∪ Mv [Φv ] ∪ ∆ ... and where
∆ := {t ∈ c′ : u, v ̸|= t} is emergent structure true of the blend but of neither input."

There are six reported dimensions (Table 10 columns, L1916): Utility, Surprise, Orig. (base),
Orig. (emrg.), Emerg. integ., Emerg. util.

### 1a. Utility U_bl(g) = G(g)
- L433: "utility Ubl (g) := G(g) ∈ {0, 1} is scored by a judge G of whether the generic space g fits both inputs"
- Computed on: the generic_space, judged with u, v, concept and structure in context (Figure 17 inputs).
- Judge output key: `generic_ok` (true/false).
- Range {0,1} per judge. Aggregation over three judges: see Section 6 below.

### 1b. Surprise S_bl(g)
- L434 (raw): "its surprise Sbl (g) := 21 dϕcos (u, g) + dϕcos (v, g) is the mean distance of g from the two inputs"
- Reconstructed: S_bl(g) = (1/2) * [ d_cos(ϕ(u), ϕ(g)) + d_cos(ϕ(v), ϕ(g)) ]
- Computed on: the embedding of the input entity name u, of v, and of the generic_space string g
  (footnote 5, L461: "the generic space is a text piece, so originality here is computed over the sentence
  embedding" - stated for originality; for surprise the same g is used).
- Embedding: all-MiniLM-L6-v2. Range [0,1] as stated.
- Exact string embedded for u and v (bare entity name vs. other form): UNSTATED (presumably the entity name).

### 1c. Originality (base) O_bl(g) = ρ(g)
- L436-437: "originality Obl (g) := ρ(g) is the distance of g from the generic spaces in other responses to
  the same item."
- Footnote 5, L461-462: "Note that the generic space is a text piece, so originality here is computed over
  the sentence embedding, rather than over relations and concepts individually as in analogy and association."
- So: one element, the whole generic_space string, embedded as one sentence; pool = generic spaces from
  other responses to the same item. See Section 2 for ρ.

### 1d. Emergent originality O(c′)
- L437: "The emergent creativity of c′ is scored by its originality O(c′ ), ..." No blend-specific formula.
- General rule, L351: "An artifact’s originality is then the mean of ρ over all its added elements."
  Added element, L346: "any e ∈ R ∪ C \ {u, v}".
- So O(c′) = mean over added elements e of c′ of ρ(e). Which elements count (heads, relations, tails of
  every triple; whether the concept name is included; whether "u"/"v"/"uv"/"emergent" triples are all
  included; whether the repeated head, usually the blend name, is counted once or per triple): UNSTATED.
- Pool for O(c′): UNSTATED whether it is the added elements of all models' c′ for the same item only, or
  shared with anything else. By L346-348 it is "the distinct added elements that all models ... produced
  for the same item".

### 1e. Emergent utility V(c′)
- L437-438: "utility V (c′ ) ∈ {0, 1} (whether each triple t ∈ c′ is feasible or coherent)"
- Judge output key: `coherent` (true/false), Figure 17 item 2.
- Computed on: the structure triples (with concept, generic space, u, v as context).

### 1f. Integration quality Q(c′)
- L438-440: "integration quality Q(c′ ) := 1 if Mu [Φu ], Mv [Φv ] ̸= ∅ (single-scope), 2 if additionally
  Mu [Φu ] ∩ Mv [Φv ] ̸= ∅ (double-scope), and 3 if additionally ∆ ̸= ∅ (double-scope emergent)."
- Judge output key: `scope` in {1,2,3}, Figure 17 item 4, using "only the correctly-tagged structure".
- Note: the formal definition's level 1 requires both projections non-empty; the judge's level 1 is
  "NO genuine shared slot", which also covers a blend where one input contributes nothing. There is no
  level 0 in either.
- Normalisation to % of maximum: UNSTATED how. INFERRED: every Emerg. integ. value in Table 10 is a
  multiple of 1/60 (1.667%), e.g. 55.0, 41.7, 8.3. With 30 items, integer Q/3 gives a 1/90 grid and cannot
  produce 55.0 or 41.7. The data fit a per-item value in {0, 0.5, 1}, i.e. (Q-1)/2 with integer Q
  (or a judge mean that happens to land there). Treat as INFERRED, not specified.

## 2. The originality function ρ(e)

- L346-350: "For an added element e of a response to inputs u, v ∈ C (i.e., any e ∈ R ∪ C \ {u, v}), ρ(e) is
  its mean cosine distance to its m nearest neighbors among the distinct added elements that all models (or
  humans, as in Section 4.3) produced for the same item, so that an element is original when nothing
  semantically close to it was produced by any model (or human)—including that same participant’s previous
  items for association, so originality implicitly captures diversity"
- m = 5 (L389).
- Pool: all models' (or, in the human comparison, humans') added elements for the same item. For the
  generic space: "the generic spaces in other responses to the same item" (L436).
- Is the human data in the LLM pool? L347-348 says "all models (or humans, as in Section 4.3)", which
  reads as separate pools for the two populations. Not stated more precisely: UNSTATED.
- Self-exclusion: for the generic space, "other responses" (L436) excludes the response's own g. For
  elements in general, whether e itself (distance 0) and the same model's other elements are excluded:
  UNSTATED. (The "including that same participant's previous items" clause applies to association.)
- "Distinct": the pool is "the distinct added elements"; the deduplication rule (exact string match,
  case/whitespace normalisation, or embedding-level) is UNSTATED. Whether two models producing the same
  string count once (so an identical string from another model is either kept at distance 0 or collapsed
  into e itself) is UNSTATED; this matters a lot for ρ.
- Pool smaller than m+1: UNSTATED.
- Is ρ computed with the 35-model pool fixed, so a new model's score depends on which other models are in
  the pool? Yes by construction (pool = all models), but the paper gives no guidance for adding a model.

## 3. Surprise for blending

See 1b: mean of two cosine distances, d(u, g) and d(v, g), where g is the generic_space string. One value
per response; no averaging over triples. Surprise does not involve the concept or structure.

## 4. Aggregation

- L508-512: "Each task score is the mean of that task’s scoring dimensions, reported as a fraction of each
  dimension’s maximum, and the overall score is the mean of the three task scores. Importantly, on artifacts
  that fail utility, every dimension is set to zero."
- Verified on Table 10 (my arithmetic): Composite = plain mean of the six columns (Utility, Surprise,
  Orig. base, Orig. emrg., Emerg. integ., Emerg. util.) to within 0.05 for all 36 rows. Overall (Table 7) =
  mean of the three task composites (e.g. gpt-5.6-sol: (45.4+55.4+64.8)/3 = 55.2).
- "each dimension's maximum": whether this is the theoretical maximum (1 for binary and distance
  dimensions, 3 for Q) or an empirical maximum is UNSTATED. Surprise / Utility ratios in Table 10 are
  0.69 to 0.86, which is consistent with mean surprise of valid blends on a 0-1 scale (INFERRED).
- Zeroing: "fail utility" for blending = G(g) = 0. Every Table 10 row has Emerg. util. <= Utility and
  Emerg. integ. <= Utility, consistent with zeroing (checked). Whether V(c′) = 0 also zeroes O(c′) or Q(c′)
  is UNSTATED (the rule names only "utility").
- With a three-judge mean, G could be fractional; how "fail" is decided then is UNSTATED. INFERRED: all 35
  model Utility and Emerg. util. values are multiples of 1/30, so G and V behave as binary per item
  (majority vote or a threshold), not as a 3-judge mean (which would give a 1/90 grid).
- Per-item averaging: model's dimension score = mean over items (implied by "% of the maximum"; the
  averaging order, per item then per model, is UNSTATED).
- Humans: "any item a participant skipped receives a score of zero on every dimension" (L498-499).
- Multiple samples per item: UNSTATED.

## 5. Inventive multiples (Definition 1, L450-472; Section 4.2, L696-707)

- L450-455, L471-472: "Let a, a′ ∈ C be two concepts invented via analogy or blending given the same input
  entities u, v ∈ C. Assume a, a′ are described by property sets P = {pj }kj=1 and P ′ = {p′j }k′j=1 ,
  respectively, where each property pj , p′j ∈ R × C is a relation-object tuple (e.g., (can be, traded)).
  Given a similarity threshold θ > 0, two properties are semantically indistinguishable, written p ≈ p′ ,
  whenever cos ϕ(p), ϕ(p′ ) ≥ θ. Then, a and a′ are τ -inventive multiples if at least τ ∈ N distinct
  properties of a (i.e., (p1 , . . . , pτ )) have unique, semantically indistinguishable counterparts in a′
  (i.e., (p′1 , . . . , p′τ ) such that pi ≈ p′i , ∀i ≤ τ )."
- Property = (relation, object) of each triple, head dropped. Table 4 (L586-593) shows properties rendered
  as "intercuts archival footage", "protects ballot", i.e. relation and tail joined.
- String embedded for ϕ(p): UNSTATED (relation + " " + tail is suggested by Table 4 but not stated).
  Which triples count (all tags, or only some): UNSTATED. Embedding model: presumably the default MiniLM,
  but not stated for this section: UNSTATED.
- θ, L698-699: "we set θ = 0.674 as the similarity threshold in Definition 1, which corresponds to the 99th
  percentile of cosine similarity over all property pairs." Which pairs ("all property pairs": all 7,868
  properties against each other, across items, across tasks, including within-concept pairs): UNSTATED.
- One-to-one: "unique ... counterparts" implies a one-to-one matching. Algorithm (greedy, Hungarian /
  maximum bipartite matching on the ≥θ graph): UNSTATED.
- Same item, different models: yes. L448: "near-identical inventions (made by different models) given the
  same inputs"; L701-702: "from another model’s concept invented for the same item".
- Symmetry: the definition counts properties of a matched into a′; it is symmetric under one-to-one
  matching, but this is not discussed.
- Reported rate: a concept "belongs to at least one τ-multiple" (Figure 6 caption, L661). Blend vs analogy:
  τ=1: 94.7% vs 36.3%; τ=2: 37.3% vs 2.6% (L705-707). Overall τ=2: 19.9% (412/2,070) (L702).
  Whether a model's two samples or same-model concepts are compared: within-family comparisons are
  between different models of the same provider (L709-717).
- Not part of the blending task score.

## 6. Blend judge (Figure 17, L1669-1710)

- Full text: `fig17_blend_judge.txt` (same folder), line wraps repaired only.
- Inputs: {u}, {v}, {concept}, {generic_space}, {structure}. Serialisation of {structure} into the prompt:
  UNSTATED.
- Output keys: "explanation" (string), "generic_ok" (bool) -> G(g), "coherent" (bool) -> V(c′),
  "scope" (1|2|3) -> Q(c′), "shared_properties" (list of strings; not used in any reported score).
- Score levels (verbatim, L1697-1700):
  "1 (single-scope): NO genuine shared slot -- no single property is organized by both inputs;
   2 (double-scope): at least one genuine shared slot -- a property BOTH inputs organize at once, a real "uv";
   3 (double-scope emergent): a genuine shared slot AND at least one genuine "emergent" triple."
- Judges: "a panel of three LLMs (Claude Haiku 4.5, gpt-o3, and GPT-5.4)" (L481-482).
- Aggregation, L1723-1724: "scored by a panel of three LLM judges ... and aggregated by their mean."
  But L1744 also refers to "the panel majority", and the Table 10 granularity (Section 4 above) fits a
  binary per-item G and V, not a raw mean. How the mean is turned into the {0,1} used by the zeroing rule:
  UNSTATED.
- Judge sampling temperature: UNSTATED.

## 7. Parse failures and invalid outputs

- Prompt demands "a SINGLE JSON object wrapped in <answer> and </answer> tags" (L1486).
- How unparseable, malformed, or off-format model responses are scored: UNSTATED. The only zero rule for
  missing data is for humans ("any item a participant skipped receives a score of zero", L498-499).
- Judge JSON parse failures: UNSTATED. Note "n = 1,023 artifacts with a complete panel" (L1728), which
  implies some artifacts lacked a complete three-judge panel; how those were scored is UNSTATED.
- Tag violations (e.g. no "uv" triple, wrong count of triples, entity-format rules in L1500-1514) are
  handled only through the judge (item 3 "Ignore a triple whose tag is wrong"); no hard filter is stated.

## 8. Table 10 reference rows (blending, % of max, L1916-1952)

| Model | Composite | Utility | Surprise | Orig. (base) | Orig. (emrg.) | Emerg. integ. | Emerg. util. |
|---|---|---|---|---|---|---|---|
| glm-4.5-air | 26.3 | 36.7 | 29.0 | 15.6 | 16.5 | 26.7 | 33.3 |
| llama-3.3-70b | 24.0 | 33.3 | 25.7 | 13.5 | 16.6 | 21.7 | 33.3 |
| qwen-2.5-72b | 22.0 | 33.3 | 24.0 | 11.8 | 16.1 | 16.7 | 30.0 |
| gpt-4o-mini | 11.1 | 16.7 | 11.5 | 5.8 | 7.7 | 8.3 | 16.7 |
| Humans | 7.4 | 12.8 | 9.7 | 6.7 | 6.3 | 1.3 | 7.7 |
| phi-4 | 4.4 | 6.7 | 4.9 | 2.2 | 2.8 | 3.3 | 6.7 |
| (top) gpt-5.6-sol | 64.8 | 83.3 | 70.5 | 35.7 | 42.7 | 76.7 | 80.0 |
| (mean over 35 LLMs) | | 43.4 (L525, L671) | | | | | |

Sanity ratios (INFERRED, dimension / Utility = mean among valid blends): Surprise 0.69-0.86,
Orig. base 0.32-0.46, Orig. emrg. 0.42-0.52 across the 35 models. Valid-generic-space -> coherent
blend conditional rate 97.1% (L671-672). Caveat: originality is pool-relative (35-model pool), so a
reimplementation with a different pool will not reproduce Orig. columns even with identical code.

## Discrepancies or ambiguities

1. Judge aggregation: "aggregated by their mean" (L1724) vs "panel majority" (L1744) vs a binary
   zeroing rule; Table 10 granularity fits binary per-item G and V. Implementer must choose.
2. Q normalisation: max is 3 per definition, but Table 10 values sit on a 1/60 grid that integer Q/3
   cannot produce; fits (Q-1)/2. Unstated.
3. Q level 1: formal definition requires both projections non-empty (L438); judge level 1 is just "no
   shared slot" (L1697). No level 0.
4. d_cos range claimed [0,1] (L345); cosine distance is [0,2] in general. Clipping unstated.
5. ρ self-exclusion and "distinct" deduplication unstated for element-level ρ (O(c′)); for g only,
   "other responses" (L436) implies excluding the response's own g. Whether identical strings from other
   models collapse is unstated and changes scores materially.
6. O(c′) element set (heads, relations, tails; concept name; repeated blend-name heads) unstated.
7. Whether failing V(c′) zeroes O(c′) and Q(c′) is unstated; only failing "utility" zeroes everything.
8. Inventive multiples: property string, embedding model, pair set for the θ percentile, and the
   one-to-one matching algorithm are unstated.
9. Parse-failure handling for model and judge outputs is unstated; 1,023 "complete panel" artifacts
   (L1728) implies incomplete panels existed.
10. Item count (30 inferred) and samples per item are not stated.
11. Figure 11 prompt says "We reward three things" and lists ORIGINALITY as of the generic space only;
    surprise is scored but not mentioned to the model (L1470-1478). Not a contradiction, but the model is
    not told about surprise.
