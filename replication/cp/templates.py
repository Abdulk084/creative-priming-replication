"""Prompt templates for Creative Priming, loaded verbatim from the authors' files.

The four templates live in paper/source/ (they are the files the paper's LaTeX pulls in with
\\lstinputlisting, Appendix "Templates"):

  creative_priming_template.txt   primer model input        placeholder {original_prompt}
  response_template.txt           response model input      placeholders {original_prompt}, {creative_prep}
  judge_template.txt              primer judge J_CP          placeholders {prompt}, {creative_prep}
  evaluation_judge_template.txt   eval quality judge         placeholders {{PROMPT}}, {{RESPONSE}},
                                                              {{PROMPT_SPECIFIC_COMPONENTS}}

Note: the figure captions in main.tex call the primer placeholder {creative_primer}, but the
template files themselves use {creative_prep}. The files are what the authors ship, so we use them.

Filling is a single pass over the template (see fill_template), so braces inside a user prompt, a
primer or a response are never treated as placeholders, and a prompt that happens to contain the
text "{creative_prep}" is not substituted a second time. The judge templates contain JSON examples
with literal braces, which is why str.format is not used.
"""

import re
from pathlib import Path

TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "paper" / "source"

TEMPLATE_FILES = {
    "primer": "creative_priming_template.txt",
    "response": "response_template.txt",
    "primer_judge": "judge_template.txt",
    "eval_judge": "evaluation_judge_template.txt",
}

# Placeholders each template must contain (checked when the template is loaded).
TEMPLATE_PLACEHOLDERS = {
    "primer": ("{original_prompt}",),
    "response": ("{original_prompt}", "{creative_prep}"),
    "primer_judge": ("{prompt}", "{creative_prep}"),
    "eval_judge": ("{{PROMPT}}", "{{RESPONSE}}", "{{PROMPT_SPECIFIC_COMPONENTS}}"),
}


def load_template(name):
    """Return the text of one of the authors' templates (name: a key of TEMPLATE_FILES).

    The file body is kept exactly as written. Only the single newline that ends the file is
    dropped.
    # GAP: the paper does not say whether the end-of-file newline is part of the prompt. Keeping
    # it would put a stray "\\n" before the end-of-turn token, so we drop that one character.
    """
    path = TEMPLATE_DIR / TEMPLATE_FILES[name]
    text = path.read_text(encoding="utf-8")
    if text.endswith("\n"):
        text = text[:-1]
    for placeholder in TEMPLATE_PLACEHOLDERS[name]:
        if placeholder not in text:
            raise ValueError(f"template {path.name} is missing placeholder {placeholder}")
    return text


PRIMER_TEMPLATE = load_template("primer")
RESPONSE_TEMPLATE = load_template("response")
PRIMER_JUDGE_TEMPLATE = load_template("primer_judge")
EVAL_JUDGE_TEMPLATE = load_template("eval_judge")


def fill_template(template, values):
    """Replace every placeholder in `template` with values[placeholder], in one pass.

    values: dict mapping the exact placeholder text (for example "{original_prompt}" or
    "{{RESPONSE}}") to the string that replaces it. Every key must occur in the template.
    Text that is substituted in is never scanned again, so it can safely contain braces,
    backslashes or even placeholder names.
    """
    for key in values:
        if key not in template:
            raise KeyError(f"placeholder {key!r} does not occur in the template")
    # Longest keys first: if one key were a prefix of another, the longer one wins.
    keys = sorted(values, key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(k) for k in keys))
    # A function replacement means backslashes in the values are copied literally.
    return pattern.sub(lambda m: str(values[m.group(0)]), template)


# --------------------------------------------------------------------------------------
# Primer and response prompts
# --------------------------------------------------------------------------------------

def primer_prompt(original_prompt, template=None):
    """Text given to the primer model pi_CP: a creative primer template, filled.

    template None means the published template (used at evaluation). Training can pass a template from
    the 32-template pool (TemplatePool below).
    """
    return fill_template(template or PRIMER_TEMPLATE, {"{original_prompt}": original_prompt})


# --------------------------------------------------------------------------------------
# The 32-template primer pool (training only)
# --------------------------------------------------------------------------------------

POOL_DIR = Path(__file__).resolve().parents[1] / "gaps" / "primer_templates"


def load_template_pool(directory=POOL_DIR):
    """[(name, text), ...] for template_01.txt .. template_NN.txt in `directory`, in file-name order.

    Each text is read the way load_template reads the published one (one end-of-file newline dropped) and
    must contain {original_prompt} exactly once.
    """
    directory = Path(directory)
    files = sorted(directory.glob("template_*.txt"))
    if not files:
        raise FileNotFoundError(f"no template_*.txt files in {directory}")
    pool = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if text.endswith("\n"):
            text = text[:-1]
        if text.count("{original_prompt}") != 1:
            raise ValueError(f"{path.name} must contain {{original_prompt}} exactly once")
        pool.append((path.stem, text))
    return pool


class TemplatePool:
    """One random primer template per prompt visit, shared by all G_CP primers of that visit.

    # GAP: G11. The paper says one of 32 templates wraps each training prompt; it does not say how one is
    # picked. We draw uniformly at random per (prompt, visit), where a visit is one epoch's pass over the
    # prompt. The draw is a hash of (seed, prompt id, visit), not a running random stream, so it does not
    # depend on the order prompts are seen in, and a resumed run makes exactly the same draws.
    # With 200 steps x 8 prompts each prompt is seen at most once, so this is one draw per prompt.
    """

    def __init__(self, directory=POOL_DIR, seed=0):
        self.directory = Path(directory)
        self.seed = int(seed)
        self.pool = load_template_pool(self.directory)
        self.names = [name for name, _ in self.pool]

    def __len__(self):
        return len(self.pool)

    def pick(self, prompt_id, visit=0):
        """Index of the template for this prompt on this visit (0-based epoch)."""
        import hashlib

        key = f"{self.seed}|{prompt_id}|{int(visit)}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % len(self.pool)

    def template(self, index):
        return self.pool[index][1]

    def messages(self, original_prompt, prompt_id, visit=0):
        """(chat messages for the primer model, template index)."""
        index = self.pick(prompt_id, visit)
        return primer_messages(original_prompt, self.template(index)), index


def response_prompt(original_prompt, primer):
    """Text given to the frozen response model: T(X, Y_CP) from Eq. cp_pipeline."""
    return fill_template(
        RESPONSE_TEMPLATE,
        {"{original_prompt}": original_prompt, "{creative_prep}": primer},
    )


# --------------------------------------------------------------------------------------
# Thinking spans (Qwen3)
# --------------------------------------------------------------------------------------

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text):
    """Remove Qwen3 thinking text and return only the answer (paper Section 4: "the thinking
    span is stripped before scoring").

    Handles the three shapes the text can take:
      "<think>...</think>answer"   normal output with thinking on
      "...</think>answer"          the chat template already opened <think> inside the prompt
      "answer<think>..."           generation stopped (max_tokens) before </think>
    In the last case the answer is everything before <think>, which is usually empty.
    Leading and trailing whitespace is removed. None is returned as "".
    """
    if text is None:
        return ""
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


# --------------------------------------------------------------------------------------
# Chat messages
# --------------------------------------------------------------------------------------
# GAP: the paper does not mention a system prompt for any of the models. Every request is a
# single user turn with no system message.

def user_messages(text):
    """One user turn, in the OpenAI / Hugging Face chat format."""
    return [{"role": "user", "content": text}]


def direct_messages(original_prompt):
    """Direct generation baseline: the original prompt as the only user turn."""
    return user_messages(original_prompt)


def primer_messages(original_prompt, template=None):
    """Chat input for the primer model pi_CP (template None = the published one)."""
    return user_messages(primer_prompt(original_prompt, template))


def response_messages(original_prompt, primer):
    """Chat input for the frozen response model, conditioned on a primer."""
    return user_messages(response_prompt(original_prompt, primer))
