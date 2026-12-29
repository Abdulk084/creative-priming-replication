"""Check the pool of 32 creative primer templates in this folder.

Run:  python gaps/primer_templates/check_templates.py
Exit code 0 means every hard check passed. Soft checks only print notes.

Hard checks
  1. template_01.txt ... template_32.txt all exist, and there are no other template_*.txt files.
  2. template_01.txt is a byte-for-byte copy of the published template
     (paper/source/creative_priming_template.txt).
  3. Every placeholder of the published template appears in each file exactly as many times as it
     does in the published one ({original_prompt}: once).
  4. No other braces: after removing the placeholders, no "{" or "}" is left.
  5. Each file ends with the same tail as the published one ("Prompt:" line, the placeholder, one
     newline), so the prompt is always the last thing the primer model reads.
  6. Filling each file with a test prompt (same single-pass rule as cp/templates.py) leaves no
     placeholder behind and puts the test prompt in exactly once.
  7. Files 02 to 32 are plain ASCII (so no em-dashes, curly quotes or other special characters).
  8. No two files are identical.

Soft checks (notes only)
  - length in bytes and words compared with the published template
  - the fixed rules of the published template are each still stated (keyword test)
  - the most similar pair of files (difflib ratio), to show the wording really varies

This script only reads files. It does not import the project code (another job may be editing it).
"""

import difflib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PUBLISHED = PROJECT / "paper" / "source" / "creative_priming_template.txt"
N_TEMPLATES = 32

# Fixed rules of the published template, as keyword tests (any one alternative is enough).
RULES = {
    "meta level, not solving the task": [
        r"meta-level", r"not solving", r"not (?:doing|completing|producing|writing|responding|answer)",
        r"do not (?:solve|attempt|write|respond|produce)", r"never complete",
        r"not to (?:write|answer|produce)", r"guidance only", r"do not give one", r"not a response",
        r"not the answer", r"without writing",
    ],
    "a few sentences": [r"a few sentences"],
    "content, not style / tone / formatting": [r"style, tone,? (?:and|or) format", r"style or tone"],
    "specific to this prompt, not generic": [r"specific", r"generic", r"particular"],
    "do not answer, no example content": [r"example content", r"sample lines"],
}


def fill(template, values):
    """Single-pass placeholder fill, same rule as cp.templates.fill_template (copied, not imported)."""
    keys = sorted(values, key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(k) for k in keys))
    return pattern.sub(lambda m: str(values[m.group(0)]), template)


def main():
    errors = []
    notes = []

    published_bytes = PUBLISHED.read_bytes()
    published = published_bytes.decode("utf-8")
    placeholders = sorted(set(re.findall(r"\{[A-Za-z_]+\}", published)))
    expected_count = {p: published.count(p) for p in placeholders}
    tail = published[published.rfind("Prompt:"):]
    pub_words = len(published.split())

    print(f"published template: {PUBLISHED.relative_to(PROJECT)}")
    print(f"  {len(published_bytes)} bytes, {pub_words} words, placeholders {expected_count}")
    print(f"  fixed tail: {tail!r}")
    print()

    # 1. files exist, nothing extra
    names = [f"template_{i:02d}.txt" for i in range(1, N_TEMPLATES + 1)]
    missing = [n for n in names if not (HERE / n).is_file()]
    extra = sorted(p.name for p in HERE.glob("template_*.txt") if p.name not in names)
    if missing:
        errors.append(f"missing files: {missing}")
    if extra:
        errors.append(f"unexpected extra template files: {extra}")

    texts = {}
    print(f"{'file':<17}{'bytes':>6}{'words':>6}{'vs pub':>8}  rules")
    for name in names:
        path = HERE / name
        if not path.is_file():
            continue
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            errors.append(f"{name}: not valid UTF-8")
            continue
        texts[name] = text

        # 2. template_01 is the published file
        if name == "template_01.txt" and raw != published_bytes:
            errors.append("template_01.txt is not a byte-for-byte copy of the published template")

        # 3. placeholder counts
        for p, n in expected_count.items():
            if text.count(p) != n:
                errors.append(f"{name}: {p} appears {text.count(p)} times, expected {n}")

        # 4. no other braces
        stripped = text
        for p in placeholders:
            stripped = stripped.replace(p, "")
        if "{" in stripped or "}" in stripped:
            errors.append(f"{name}: has braces other than the placeholders")

        # 5. same tail
        if not text.endswith(tail):
            errors.append(f"{name}: does not end with the published tail {tail!r}")

        # 6. filling works
        test_prompt = "TEST PROMPT with {braces} and {original_prompt} inside"
        filled = fill(text, {p: test_prompt for p in placeholders})
        if filled.count(test_prompt) != sum(expected_count.values()):
            errors.append(f"{name}: test prompt not inserted the expected number of times")
        if filled.replace(test_prompt, "").count("{original_prompt}") != 0:
            errors.append(f"{name}: a placeholder is left after filling")

        # 7. ASCII for our own files
        if name != "template_01.txt" and not raw.isascii():
            bad = sorted({c for c in text if ord(c) > 127})
            errors.append(f"{name}: non-ASCII characters {bad}")

        # soft: rules and length
        low = text.lower()
        missing_rules = [r for r, pats in RULES.items() if not any(re.search(p, low) for p in pats)]
        if missing_rules:
            notes.append(f"{name}: rule keywords not found: {missing_rules}")
        words = len(text.split())
        ratio = len(raw) / len(published_bytes)
        print(f"{name:<17}{len(raw):>6}{words:>6}{ratio:>8.2f}  "
              f"{'all 5' if not missing_rules else 'missing ' + str(len(missing_rules))}")

    # 8. no duplicates, and the most similar pair
    seen = {}
    for name, text in texts.items():
        if text in seen:
            errors.append(f"{name} is identical to {seen[text]}")
        seen.setdefault(text, name)
    body = {n: t[: -len(tail)] if t.endswith(tail) else t for n, t in texts.items()}
    pairs = []
    keys = sorted(body)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            pairs.append((difflib.SequenceMatcher(None, body[a], body[b]).ratio(), a, b))
    pairs.sort(reverse=True)

    sizes = [len(t.encode("utf-8")) for n, t in texts.items() if n != "template_01.txt"]
    print()
    if sizes:
        print(f"templates 02-32: bytes min {min(sizes)}, mean {sum(sizes) / len(sizes):.0f}, "
              f"max {max(sizes)} (published: {len(published_bytes)})")
    if pairs:
        print("most similar pairs (difflib ratio on the text before the fixed tail):")
        for r, a, b in pairs[:3]:
            print(f"  {r:.2f}  {a}  {b}")
        print(f"mean pairwise ratio: {sum(p[0] for p in pairs) / len(pairs):.2f}")

    for n in notes:
        print("NOTE:", n)
    print()
    if errors:
        for e in errors:
            print("FAIL:", e)
        print(f"RESULT: FAIL ({len(errors)} problems)")
        return 1
    print(f"RESULT: PASS ({len(texts)} templates, all hard checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
