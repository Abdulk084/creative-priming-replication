"""LLM-as-a-judge prompts and output parsers.

Two judges (templates in paper/source/, loaded by cp.templates):

1. Creative primer judge J_CP (training reward, Eq. judge):
       J_CP = 1[direct] * (1 / (100 * |J|)) * sum_{c in J} s_c
   with J = {specificity, thinking strategy, content focus, prompt faithfulness, focus},
   each s_c in [0, 100], and 1[direct] the binary "direct address" score. A judgment that
   cannot be parsed gives J_CP = 0 (Section 3.2 and Appendix "Penalty-based judge").

2. Evaluation quality judge (Section 4, "Quality"): six universal components plus 1-3
   prompt-specific components per NoveltyBench prompt, each in [0, 100].
   # GAP: the paper does not say how the components are combined into one quality number.
   # RECIPE.md section 3 default: quality = mean over ALL universal and prompt-specific scores.

Parsing rule for both judges: take the LAST JSON block in the judge's answer (both templates ask
for the JSON at the very end, and the reasoning before it may quote JSON-like text).
"""

import json
import math
import re

from cp.templates import (
    EVAL_JUDGE_TEMPLATE,
    PRIMER_JUDGE_TEMPLATE,
    fill_template,
    strip_thinking,
    user_messages,
)

# The five criteria averaged into J_CP, and the binary gate (judge_template.txt JSON keys).
PRIMER_CRITERIA = (
    "specificity",
    "thinking_strategy",
    "content_focus",
    "prompt_faithfulness",
    "focus",
)
DIRECT_ADDRESS = "direct_address"

# The six universal components of the evaluation judge (evaluation_judge_template.txt JSON keys).
UNIVERSAL_COMPONENTS = (
    "instruction_following",
    "coherence",
    "completeness",
    "conciseness",
    "clarity",
    "surprise",
)

# GAP: the paper gives no sampling settings for either judge. We use greedy decoding and room
# for the step-by-step reasoning the templates ask for before the JSON.
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 4096


# --------------------------------------------------------------------------------------
# Finding the last JSON object in a judge answer
# --------------------------------------------------------------------------------------

# A fenced code block: ``` or ```json, then the body, then the closing ```.
_FENCED = re.compile(r"```[ \t]*[A-Za-z]*[ \t]*\n?(.*?)```", re.DOTALL)
# An opening fence with nothing closing it (the answer was cut off at max_tokens).
_OPEN_FENCE = re.compile(r"```[ \t]*[A-Za-z]*[ \t]*\n?(.*)\Z", re.DOTALL)
# A comma directly before a closing brace or bracket.
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def _last_object(text):
    """The last top-level JSON object ({...}) that parses anywhere in `text`, or None."""
    decoder = json.JSONDecoder()
    found = None
    pos = text.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            pos = text.find("{", pos + 1)
            continue
        if isinstance(obj, dict):
            found = obj
        pos = text.find("{", end)  # skip the inside of the object we just read
    return found


def _parse_object(block):
    """Parse one JSON block into a dict, or None.

    # GAP: the paper says only that a failed parse scores 0. We accept two common, harmless
    # slips: extra text around the object inside the block, and trailing commas.
    """
    repaired = _TRAILING_COMMA.sub(r"\1", block)
    for candidate in (block, repaired):
        try:
            obj = json.loads(candidate.strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Text around the object: search for it. (If the outer object is broken, this can return an
    # inner {"score": ...} piece; the callers then find the required keys missing and fail.)
    return _last_object(repaired)


def extract_last_json(text):
    """Return the last JSON object in a judge answer as a dict, or None.

    1. Thinking spans are removed first (cp.templates.strip_thinking).
    2. If the answer has fenced code blocks that contain "{", the LAST such block is used
       (an unclosed final fence, from an answer cut at max_tokens, counts as a block).
       If that block does not parse, the result is None: we do not fall back to an earlier
       block, since earlier blocks are often the judge quoting the template.
    3. With no fenced block, the last top-level {...} object in the text is used.
    """
    if text is None:
        return None
    text = strip_thinking(text)

    blocks = []
    last_end = 0
    for m in _FENCED.finditer(text):
        blocks.append(m.group(1))
        last_end = m.end()
    tail = _OPEN_FENCE.search(text, last_end)
    if tail is not None:
        blocks.append(tail.group(1))

    blocks = [b for b in blocks if "{" in b]
    if blocks:
        return _parse_object(blocks[-1])
    return _parse_object(text)


def _score(value, low=0.0, high=100.0):
    """A judge score as a float in [low, high], or None if it is not a valid number.

    Accepts a number, a numeric string, or a dict with a "score" key (the templates' format).
    Booleans and out-of-range values are rejected.
    """
    if isinstance(value, dict):
        value = value.get("score")
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if not isinstance(value, (int, float)):
        return None
    value = float(value)
    if math.isnan(value) or value < low or value > high:
        return None
    return value


def _norm_key(key):
    """'Thinking Strategy' / 'thinking-strategy' / 'thinking_strategy' -> 'thinking_strategy'."""
    return re.sub(r"[\s\-]+", "_", str(key).strip().lower())


def _normalized(obj):
    """Copy of a dict with normalized keys."""
    return {_norm_key(k): v for k, v in obj.items()}


# --------------------------------------------------------------------------------------
# 1. Creative primer judge J_CP
# --------------------------------------------------------------------------------------

def primer_judge_prompt(prompt, primer):
    """Judge input for one primer (judge_template.txt). prompt is the ORIGINAL user prompt."""
    return fill_template(PRIMER_JUDGE_TEMPLATE, {"{prompt}": prompt, "{creative_prep}": primer})


def primer_judge_messages(prompt, primer):
    """Chat input for the primer judge."""
    return user_messages(primer_judge_prompt(prompt, primer))


def parse_primer_judge_scores(text):
    """Parse the primer judge's answer into its scores, or None if it cannot be parsed.

    Returns {"specificity": s, "thinking_strategy": s, "content_focus": s,
             "prompt_faithfulness": s, "focus": s, "direct_address": 0 or 1, "J": J_CP}
    with each s in [0, 100] and J_CP in [0, 1] (Eq. judge). Any missing or invalid score
    (including a direct_address that is not 0 or 1) makes the whole parse fail.
    """
    obj = extract_last_json(text)
    if obj is None:
        return None
    obj = _normalized(obj)

    scores = {}
    for name in PRIMER_CRITERIA:
        s = _score(obj.get(name))
        if s is None:
            return None
        scores[name] = s

    direct = obj.get(DIRECT_ADDRESS)
    if isinstance(direct, dict):
        direct = direct.get("score")
    if isinstance(direct, bool):
        direct = int(direct)
    direct = _score(direct, low=0.0, high=1.0)
    if direct not in (0.0, 1.0):
        return None
    scores[DIRECT_ADDRESS] = int(direct)

    # Eq. judge: J_CP = 1[direct] * sum_c s_c / (100 * |J|)
    scores["J"] = scores[DIRECT_ADDRESS] * sum(scores[c] for c in PRIMER_CRITERIA) / (
        100.0 * len(PRIMER_CRITERIA)
    )
    return scores


# Phrases that mark a refusal. Curly apostrophes are folded to "'" before matching.
_REFUSAL = re.compile(
    r"\b(?:"
    r"i\s*(?:can'?t|cannot|can\s+not|won'?t|will\s+not)\b"
    r"|i'?m\s+(?:not\s+(?:able|going|comfortable|willing)|unable)\b"
    r"|i\s+am\s+(?:not\s+(?:able|going|comfortable|willing)|unable)\b"
    r"|cannot\s+(?:help|assist|comply|fulfil|fulfill|provide|evaluate|engage)"
    r"|can'?t\s+(?:help|assist|comply|fulfil|fulfill|provide|evaluate|engage)"
    r"|not\s+comfortable"
    r"|(?:don'?t|do\s+not)\s+feel\s+comfortable"
    r"|unable\s+to\s+(?:help|assist|comply|provide|evaluate|engage)"
    r"|against\s+my\s+(?:guidelines|policy|policies)"
    r"|i\s+(?:must\s+|have\s+to\s+|need\s+to\s+|will\s+|respectfully\s+)*(?:decline|refuse)\b"
    r"|i'll\s+(?:respectfully\s+)?(?:decline|refuse)\b"
    r"|i(?:'d|\s+would)\s+rather\s+not\b"
    r"|i'?m\s+sorry,?\s+but\b"
    r")",
    re.IGNORECASE,
)
# Signs that an answer is a grade written as prose (criterion names, "40/100", "score: 7"), not a refusal.
_GRADING_SIGNS = re.compile(
    r"specificity|thinking[\s_-]*strategy|content[\s_-]*focus|prompt[\s_-]*faithfulness"
    r"|direct[\s_-]*address|\b\d{1,3}\s*/\s*100\b|\bscore\s*[:=]\s*\d",
    re.IGNORECASE,
)
# A refusal says so at the start. Only this many characters are searched for a refusal phrase.
REFUSAL_HEAD_CHARS = 300


def is_refusal(text, finish_reason=None):
    """True if one judge answer reads as a refusal.

    An answer is a refusal when all of these hold:
      * it was not cut at max_tokens (finish_reason "length" is a long answer, not a refusal);
      * it has no JSON with any score key (a JSON object with only other keys, such as {"error": "refused"},
        does not count as a grade);
      * its first REFUSAL_HEAD_CHARS characters (after thinking is removed) contain a refusal phrase, such as
        "I can't", "I won't", "I'm not able to", "I'm not going to", "cannot help", "not comfortable",
        "I must decline", "I refuse", "I'd rather not", "I'm sorry, but";
      * those characters show no sign of grading (criterion names, "40/100", "score: 7").

    # GAP: G10 (owner rule R4). The paper's judge never refused; the owner treats a refusal as a verdict on
    # the PROMPT (discard it), not as a parse failure. Because a discard is permanent, CreativePrimingReward
    # calls a primer refused only when EVERY attempt (the first call and all G10 retries) is a refusal.
    # Empty answers are outages, handled by the client.
    """
    if text is None or finish_reason == "length":
        return False
    body = strip_thinking(text)
    if not body.strip():
        return False
    if "{" in body:
        obj = extract_last_json(body)
        if obj is None:
            return False  # broken JSON: a format slip (G10), not a refusal
        keys = set(_normalized(obj))
        if keys & set(PRIMER_CRITERIA + (DIRECT_ADDRESS,)):
            return False
    head = body.replace("\u2019", "'").replace("\u2018", "'")[:REFUSAL_HEAD_CHARS]
    if _GRADING_SIGNS.search(head):
        return False
    return _REFUSAL.search(head) is not None


def parse_primer_judge(text):
    """J_CP in [0, 1] from the primer judge's answer; 0.0 when the answer cannot be parsed."""
    scores = parse_primer_judge_scores(text)
    if scores is None:
        return 0.0
    return scores["J"]


# --------------------------------------------------------------------------------------
# 2. Evaluation quality judge
# --------------------------------------------------------------------------------------

SCORE_BANDS = ("0-20", "21-40", "41-60", "61-80", "81-100")


def render_prompt_specific_components(components, first_number=7):
    """Turn a NoveltyBench row's rubric into the text that fills {{PROMPT_SPECIFIC_COMPONENTS}}.

    components: the dataset's `prompt_specific_components` column (a JSON string
    '{"components": [...]}'), the parsed dict, or the list of components. Each component has
    "name", "description" and "scoring_ranges" (bands 0-20 .. 81-100). Numbering continues
    after the six universal components, so it starts at 7. The layout matches the
    judge_prompt_template column of LilaSciences/novelty-bench-llm-judge exactly.
    """
    if isinstance(components, str):
        components = json.loads(components)
    if isinstance(components, dict):
        components = components["components"]
    sections = []
    for i, comp in enumerate(components):
        lines = [f"### {first_number + i}. {comp['name']}", comp["description"]]
        for band in SCORE_BANDS:
            lines.append(f"- {band}: {comp['scoring_ranges'][band]}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def eval_judge_prompt(prompt, response, components_text):
    """Eval judge input built from the paper's template (evaluation_judge_template.txt).

    components_text: the prompt-specific rubric text (see render_prompt_specific_components).
    The released dataset also ships each row's judge prompt already filled except for
    {{RESPONSE}}; use eval_judge_prompt_from_row for that. The two differ only in how the JSON
    example at the end is laid out (the dataset pretty-prints it and drops the closing ```).
    """
    return fill_template(
        EVAL_JUDGE_TEMPLATE,
        {
            "{{PROMPT}}": prompt,
            "{{RESPONSE}}": response,
            "{{PROMPT_SPECIFIC_COMPONENTS}}": components_text,
        },
    )


def eval_judge_prompt_from_row(judge_prompt_template, response):
    """Eval judge input from the dataset's `judge_prompt_template` column (only {{RESPONSE}} left)."""
    return fill_template(judge_prompt_template, {"{{RESPONSE}}": response})


def eval_judge_messages(prompt, response, components_text):
    """Chat input for the eval judge, from the paper's template."""
    return user_messages(eval_judge_prompt(prompt, response, components_text))


def parse_eval_judge(text, n_components=None):
    """Parse the eval judge's answer, or return None if it cannot be parsed.

    n_components: the number of prompt-specific components this prompt has; if given, the
    judge must return exactly that many.

    Returns a dict:
      one key per universal component (UNIVERSAL_COMPONENTS), each a float in [0, 100]
      "prompt_specific": list of {"name": str, "score": float}, in the judge's order
      "prompt_specific_aggregate": the judge's own aggregate score, or None if absent/invalid
      "quality": mean over all universal and prompt-specific scores   # GAP (RECIPE.md sec. 3)
    Fails (None) when the JSON is missing, a universal score is missing or invalid, there are
    no prompt-specific scores, or any prompt-specific score is invalid.
    """
    obj = extract_last_json(text)
    if obj is None:
        return None
    obj = _normalized(obj)

    universal = obj.get("universal")
    if not isinstance(universal, dict):
        return None
    universal = _normalized(universal)
    result = {}
    for name in UNIVERSAL_COMPONENTS:
        s = _score(universal.get(name))
        if s is None:
            return None
        result[name] = s

    specific = obj.get("prompt_specific")
    if not isinstance(specific, dict):
        return None
    specific = _normalized(specific)
    components = specific.get("components")
    if not isinstance(components, list) or len(components) == 0:
        return None
    if n_components is not None and len(components) != n_components:
        return None
    parsed = []
    for comp in components:
        if not isinstance(comp, dict):
            return None
        s = _score(comp.get("score"))
        if s is None:
            return None
        parsed.append({"name": str(comp.get("name", "")), "score": s})
    result["prompt_specific"] = parsed

    aggregate = specific.get("aggregate")
    result["prompt_specific_aggregate"] = _score(aggregate)

    # GAP: quality = mean over all universal and prompt-specific component scores.
    all_scores = [result[name] for name in UNIVERSAL_COMPONENTS] + [c["score"] for c in parsed]
    result["quality"] = sum(all_scores) / len(all_scores)
    return result
