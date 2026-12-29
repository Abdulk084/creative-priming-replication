"""Kombine blending task, arXiv 2509.21043v6. Prompt (Fig 11) and entities (Table 5) are VERBATIM from the PDF.

Earlier docstring below describes the superseded paraphrase; kept for the record.

NOT the authors' verbatim prompt text - no code or data was released, and the paper's figures are
base64 images. This is a functional reimplementation from the SPEC obtained from Fig 11:
exactly one blend; a single JSON object inside <answer></answer> and nothing else; keys "concept",
"generic_space", "structure"; structure is 4-6 {"triple": [h, r, t], "from": TAG} entries; TAG in
{u, v, uv, emergent}; relations 1-3 words; entities short and concrete; a genuine blend carries at
least one "uv" and at least one "emergent". Their in-prompt example is "cyborg" (organism+machine).

Any difference in wording from the authors' prompt is a reimplementation difference and is a
limitation of this work, not of their benchmark.
"""
import json, random, re

# Appendix B / Table 5: all 283 entities over 21 domains, extracted from the paper PDF (v6).
_HERE = __import__("pathlib").Path(__file__).resolve().parent
DOMAINS = __import__("json").loads((_HERE / "table5_entities.json").read_text())
TAGS = ("u", "v", "uv", "emergent")

# Figure 11, verbatim from the paper PDF (v6). Filled with str.replace, not .format: it contains JSON braces.
BLEND_PROMPT_RAW = (_HERE / "fig11_blend_prompt.txt").read_text()


def blend_prompt(u, v):
    return BLEND_PROMPT_RAW.replace("{u}", u).replace("{v}", v)


def make_pairs(n, seed):
    """Cross-domain pairs, as Appendix B specifies. Fixed seed; one list shared by both arms."""
    rng = random.Random(seed)
    names = list(DOMAINS)
    seen, pairs = set(), []
    while len(pairs) < n:
        da, db = rng.sample(names, 2)
        u, v = rng.choice(DOMAINS[da]), rng.choice(DOMAINS[db])
        key = tuple(sorted((u, v)))
        if u == v or key in seen:   # some entities sit in two domains (e.g. Photosynthesis)
            continue
        seen.add(key)
        pairs.append({"id": f"{len(pairs):03d}", "u": u, "v": v, "domain_u": da, "domain_v": db})
    return pairs


_ANS = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_OBJ = re.compile(r"\{.*\}", re.DOTALL)


def parse_blend(text):
    """Return (blend_dict, None) or (None, reason). A parse failure is DATA (control C5)."""
    if not text or not text.strip():
        return None, "empty"
    m = _ANS.search(text)
    body = m.group(1) if m else None
    if body is None:
        m2 = _OBJ.search(text)
        if not m2:
            return None, "no_answer_tag_no_object"
        body, tag_missing = m2.group(0), True
    else:
        tag_missing = False
    m3 = _OBJ.search(body)
    if not m3:
        return None, "no_json_object"
    try:
        obj = json.loads(m3.group(0))
    except Exception:
        return None, "json_decode_error"
    if not isinstance(obj, dict):
        return None, "not_an_object"
    for k in ("concept", "generic_space", "structure"):
        if k not in obj:
            return None, f"missing_key:{k}"
    if not isinstance(obj["structure"], list) or not obj["structure"]:
        return None, "structure_not_list"
    triples = []
    for ent in obj["structure"]:
        if not isinstance(ent, dict) or "triple" not in ent or "from" not in ent:
            continue
        t, frm = ent["triple"], str(ent["from"]).strip().lower()
        if not (isinstance(t, list) and len(t) == 3):
            continue
        triples.append({"triple": [str(x) for x in t], "from": frm if frm in TAGS else "invalid"})
    if not triples:
        return None, "no_valid_triples"
    return {"concept": str(obj["concept"]), "generic_space": str(obj["generic_space"]),
            "structure": triples, "missing_answer_tag": tag_missing}, None


def tag_counts(blend):
    c = {t: 0 for t in TAGS}
    c["invalid"] = 0
    for e in blend["structure"]:
        c[e["from"]] = c.get(e["from"], 0) + 1
    return c


def is_genuine(blend):
    """Fig 11's own criterion: at least one uv AND at least one emergent. SELF-REPORTED (control C1)."""
    c = tag_counts(blend)
    return c["uv"] >= 1 and c["emergent"] >= 1
