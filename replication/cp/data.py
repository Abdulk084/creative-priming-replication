"""Datasets for the Creative Priming replication.

1. Training prompts: LilaSciences/infinite-chats-scored (26,066 rows), filtered as in the paper
   (Section "Training data"): an LLM judge rated each prompt on three 0-3 axes (open-endedness,
   complexity, creative potential); keep prompts whose combined score is >= 6. The dataset card adds
   that the paper's subset also requires is_well_formed = True, which gives exactly 21,075 prompts.

2. Evaluation prompts: LilaSciences/novelty-bench-llm-judge (100 NoveltyBench "curated" prompts,
   each with its prompt-specific judge components and a ready-made judge prompt).

Both are read from the local parquet snapshots under data/ (downloaded with `hf download`), and the
prepared versions are written as jsonl under data/prepared/ by scripts/prep_data.py.

3. Train/eval overlap check (G20m): training prompts that repeat a NoveltyBench prompt are dropped.

4. Discarded prompts (owner rule R4): ids in data/prepared/discard_ids.json are never trained on.
   The list is read through cp/discard.py, so prep_data and load_train_prompts see the same ids,
   including ids the training run adds when the grader refuses a prompt.
"""

import difflib
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
INFINITE_CHATS_DIR = DATA_DIR / "infinite-chats-scored"
NOVELTYBENCH_DIR = DATA_DIR / "novelty-bench-llm-judge"
PREPARED_DIR = DATA_DIR / "prepared"
TRAIN_JSONL = PREPARED_DIR / "train_cp.jsonl"
EVAL_JSONL = PREPARED_DIR / "noveltybench.jsonl"

AXES = ("filter_open_ended", "filter_complexity", "filter_creative_potential")
MIN_SCORE = 6  # paper: "only prompts with a combined score >= 6 are retained"
PAPER_TRAIN_COUNT = 21075
EVAL_COUNT = 100


# --------------------------------------------------------------------------------------
# jsonl helpers
# --------------------------------------------------------------------------------------

def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_write_text(path, text):
    """Write a whole file so that a crash leaves either the old file or the new one, never half.

    The text goes to a temporary file in the same folder, is flushed to disk, and then renamed over
    the target (a rename inside one folder is atomic on macOS and Linux).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        mode = path.stat().st_mode & 0o777  # keep the old file's permissions
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask  # what a plain open(path, "w") would give
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.chmod(tmp, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_jsonl_atomic(path, rows):
    """write_jsonl, but atomic (see atomic_write_text)."""
    atomic_write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def repair_jsonl(path, key="id"):
    """Make an append-only jsonl cache safe to reuse after a crash. Returns a small report dict.

    A process killed while appending can leave a torn last line (half a JSON object). That line is
    cut off, so its prompt is simply generated again. A bad line anywhere else is NOT a crash
    artefact, so it raises instead of silently losing data. Rows that repeat an earlier `key` are
    dropped, keeping the first one (the one any earlier reader already used). The file is rewritten
    (atomically) only if something changed.
    """
    path = Path(path)
    report = {"rows": 0, "torn_last_line": False, "duplicates_dropped": 0, "rewritten": False}
    if not path.exists():
        return report
    lines = path.read_text(encoding="utf-8").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    rows, seen = [], set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                report["torn_last_line"] = True
                continue
            raise ValueError(f"{path}: line {i + 1} is not valid JSON and is not the last line") from None
        if row.get(key) in seen:
            report["duplicates_dropped"] += 1
            continue
        seen.add(row.get(key))
        rows.append(row)
    report["rows"] = len(rows)
    if report["torn_last_line"] or report["duplicates_dropped"]:
        write_jsonl_atomic(path, rows)
        report["rewritten"] = True
    return report


def _parquet_files(directory):
    files = sorted(Path(directory).glob("data/*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no parquet files under {directory}/data/ (is the dataset download finished? "
            "see logs/downloads.log)"
        )
    return files


# --------------------------------------------------------------------------------------
# 1. Training prompts (Infinite-Chats, scored)
# --------------------------------------------------------------------------------------

def load_infinite_chats(directory=INFINITE_CHATS_DIR):
    """The full scored dataset as a DataFrame (26,066 rows)."""
    return pd.concat([pd.read_parquet(p) for p in _parquet_files(directory)], ignore_index=True)


def first_user_turn(messages):
    """The prompt text of one Infinite-Chats row: the content of the first user message.

    # GAP: the paper does not say which text is "the prompt" for multi-turn rows (about a third of
    # the rows hold 2+ turns). We use the first user turn: it is the text the dataset card calls the
    # prompt ("all with distinct prompt text": the first user turns of the 21,075 kept rows are all
    # distinct, the lm_judge_annotation.original_query column is not).
    """
    for message in messages:
        if message["role"] == "user":
            return message["content"]
    raise ValueError("conversation has no user turn")


def filter_creative(df, min_score=MIN_SCORE, require_well_formed=True):
    """Apply the paper's filter. The combined score is recomputed as the sum of the three axes
    (equal to the released filter_score column on every row; checked in scripts/prep_data.py)."""
    combined = df[list(AXES)].sum(axis=1)
    keep = combined >= min_score
    if require_well_formed:
        keep &= df["is_well_formed"].astype(bool)
    return df[keep].copy()


def training_rows(df):
    """Rows for data/prepared/train_cp.jsonl: id, prompt, and the three axis scores."""
    rows = []
    for rec in df.itertuples(index=False):
        rows.append({
            "id": rec.conversation_id,
            "prompt": first_user_turn(rec.messages),
            "open_ended": int(rec.filter_open_ended),
            "complexity": int(rec.filter_complexity),
            "creative_potential": int(rec.filter_creative_potential),
            "filter_score": int(rec.filter_score),
            "n_turns": int(len(rec.messages)),
        })
    return rows


def drop_discarded(rows, discard_path=None):
    """(kept rows, dropped ids) after removing every id listed in the discard file (owner rule R4).

    # GAP: G20e. The paper trains on all 21,075 prompts. The owner chose to never train on prompts
    # listed in data/prepared/discard_ids.json (found to request sexual content, or refused by the
    # primer grader during training). There is no upfront content filter: ids are added when found.
    """
    from cp import discard as _discard

    # Resolve the default path here: the task spec says load_discard_ids(None) means the default file,
    # but cp/discard.py as written returns an empty set for None. Passing a real path works either way.
    if discard_path is None:
        discard_path = getattr(_discard, "DISCARD_FILE", PREPARED_DIR / "discard_ids.json")
    discard = _discard.load_discard_ids(discard_path)
    kept = [r for r in rows if r["id"] not in discard]
    dropped = [r["id"] for r in rows if r["id"] in discard]
    return kept, dropped


def load_train_prompts(path=TRAIN_JSONL, limit=None, skip_discarded=True, discard_path=None):
    """Prepared training prompts (list of dicts with at least id and prompt).

    skip_discarded   drop ids listed in the discard file (default True, owner rule R4). The file is
                     read on every call, so ids added by a training run are skipped after a restart
                     and in a second epoch. limit is applied after the discards are removed.
    discard_path     None uses cp/discard.py's default (data/prepared/discard_ids.json).
    """
    rows = read_jsonl(path)
    if skip_discarded:
        rows, _ = drop_discarded(rows, discard_path)
    return rows[:limit] if limit else rows


# --------------------------------------------------------------------------------------
# 2. Evaluation prompts (NoveltyBench with judge components)
# --------------------------------------------------------------------------------------

def load_noveltybench_df(directory=NOVELTYBENCH_DIR):
    return pd.concat([pd.read_parquet(p) for p in _parquet_files(directory)], ignore_index=True)


def noveltybench_rows(df):
    """Rows for data/prepared/noveltybench.jsonl. n_components = number of prompt-specific judge
    components (1-3), so the judge parser can check the judge returned all of them."""
    rows = []
    for rec in df.itertuples(index=False):
        comps = json.loads(rec.prompt_specific_components)["components"]
        rows.append({
            "id": rec.id,
            "prompt": rec.prompt,
            "prompt_specific_components": rec.prompt_specific_components,
            "judge_prompt_template": rec.judge_prompt_template,
            "n_components": len(comps),
            "component_names": [c["name"] for c in comps],
        })
    return rows


def load_eval_prompts(path=EVAL_JSONL, limit=None, ids=None):
    """Prepared NoveltyBench prompts. ids: optional list of ids to keep (in file order)."""
    rows = read_jsonl(path)
    if ids:
        wanted = set(ids)
        rows = [r for r in rows if r["id"] in wanted]
    return rows[:limit] if limit else rows


# --------------------------------------------------------------------------------------
# 3. Train/eval overlap check (G20m)
# --------------------------------------------------------------------------------------
# GAP: G20m. The paper does not say whether any training prompt repeats an eval prompt. We drop
# training prompts that match one of the 100 NoveltyBench prompts and report how many.
#
# Two checks run by default, both cheap and model-free:
#   exact   equal after Unicode NFKC, case folding and whitespace collapsing (normalize_prompt).
#   near    character similarity ratio >= NEAR_DUP_RATIO between the two texts after the same
#           normalisation plus punctuation removal (normalize_loose). The ratio is difflib's
#           2 * matched characters / total characters.
# Why a character ratio and 0.9: NoveltyBench prompts are short (17 to 235 characters, one or two
# sentences). Word n-gram overlap is unstable on such short texts (one changed word in a five-word
# prompt removes most trigrams). A ratio of 0.9 still matches spelling, punctuation and one-word
# edits ("Name a color" vs "Name a colour!" = 0.96) but not a different task with the same opening
# ("Tell me a joke" vs "Tell me a story" = 0.76). It plays the role of GAPS.md's "embedding cos >
# 0.95": only near copies are caught. The embedding check itself needs a model; it is available as
# embedding_overlap() and scripts/prep_data.py --overlap_embed_model, off by default.
# Containment (the whole eval prompt appears inside a longer training prompt) is only reported, not
# dropped: such a prompt asks for more than the eval prompt does, so it is a related task, not a copy.

NEAR_DUP_RATIO = 0.9
NEAR_MISS_RATIO = 0.8  # pairs from here up to NEAR_DUP_RATIO are reported (ids only) for a human look
EMBED_DUP_COS = 0.95
CONTAIN_MIN_CHARS = 20  # shorter eval prompts ("Tell me a joke") occur inside many unrelated prompts

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


def normalize_prompt(text):
    """Text for the exact-match check: NFKC, case-folded, runs of whitespace -> one space, stripped."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def normalize_loose(text):
    """Text for the near-duplicate check: normalize_prompt, then punctuation removed."""
    return _WS.sub(" ", _PUNCT.sub(" ", normalize_prompt(text))).strip()


def find_overlap(train_rows, eval_rows, near_ratio=NEAR_DUP_RATIO, contain_min_chars=CONTAIN_MIN_CHARS,
                 miss_ratio=NEAR_MISS_RATIO):
    """Match every training prompt against every eval prompt.

    Returns a dict:
      exact        [{"train_id", "eval_id"}]               exact matches after normalize_prompt
      near         [{"train_id", "eval_id", "ratio"}]      ratio >= near_ratio (and not exact)
      near_misses  [{"train_id", "eval_id", "ratio", "words", "words_changed"}]  miss_ratio <= ratio <
                   near_ratio: not dropped, listed so a person can look (words = word counts of the
                   training and eval prompt, words_changed = words in the training prompt that differ)
      contains     [{"train_id", "eval_id"}]               report only (not dropped)
      drop_ids     sorted ids of training prompts to drop (exact or near)
      closest      the 5 highest ratios at or above miss_ratio (empty if none), with ids
    Only ids and numbers are returned, never prompt texts.
    """
    ev = [(r["id"], normalize_prompt(r["prompt"]), normalize_loose(r["prompt"])) for r in eval_rows]
    exact_index = {}
    for eid, strict, _ in ev:
        exact_index.setdefault(strict, []).append(eid)
    exact, near, contains, closest = [], [], [], []
    matcher = difflib.SequenceMatcher(autojunk=False)
    # The ratio is 2M / (len a + len b) with M <= min(len a, len b), so ratio >= r needs
    # min/max length >= r / (2 - r). Pairs outside that length band are skipped without matching.
    floor = min(near_ratio, miss_ratio)
    band = floor / (2.0 - floor) if floor > 0 else 0.0
    near_misses = []
    train = [(r["id"], normalize_prompt(r["prompt"]), normalize_loose(r["prompt"])) for r in train_rows]
    for eid, e_strict, e_loose in ev:
        matcher.set_seq2(e_loose)
        le = len(e_loose)
        for tid, t_strict, t_loose in train:
            if t_strict == e_strict:
                continue  # counted as exact below
            if le >= contain_min_chars and e_strict in t_strict:
                contains.append({"train_id": tid, "eval_id": eid})
            lt = len(t_loose)
            if not lt or not le or min(lt, le) / max(lt, le) < band:
                continue
            matcher.set_seq1(t_loose)
            if matcher.real_quick_ratio() < floor or matcher.quick_ratio() < floor:
                continue
            ratio = matcher.ratio()
            if ratio < floor:
                continue
            closest.append((ratio, tid, eid))
            if ratio >= near_ratio:
                near.append({"train_id": tid, "eval_id": eid, "ratio": round(ratio, 4)})
            else:
                tw, ew = t_loose.split(), e_loose.split()
                ops = difflib.SequenceMatcher(None, tw, ew, autojunk=False).get_opcodes()
                changed = sum(i2 - i1 for op, i1, i2, _, _ in ops if op != "equal")
                near_misses.append({"train_id": tid, "eval_id": eid, "ratio": round(ratio, 4),
                                    "words": [len(tw), len(ew)], "words_changed": changed})
    for tid, t_strict, _ in train:
        for eid in exact_index.get(t_strict, []):
            exact.append({"train_id": tid, "eval_id": eid})
    closest.sort(reverse=True)
    drop_ids = sorted({m["train_id"] for m in exact} | {m["train_id"] for m in near})
    return {
        "exact": exact,
        "near": near,
        "near_misses": near_misses,
        "contains": contains,
        "drop_ids": drop_ids,
        "closest": [{"train_id": t, "eval_id": e, "ratio": round(r, 4)} for r, t, e in closest[:5]],
    }


def embedding_overlap(train_ids, train_emb, eval_ids, eval_emb, threshold=EMBED_DUP_COS, chunk=4096):
    """Training ids whose embedding has cosine > threshold with any eval prompt (G20m's model check).

    train_emb [N, D] and eval_emb [M, D] must have unit-length rows (cp.clients.Embedder does this).
    Returns ([{"train_id", "eval_id", "cos"}], max cosine seen).
    """
    import numpy as np

    train_emb = np.asarray(train_emb, dtype=np.float32)
    eval_emb = np.asarray(eval_emb, dtype=np.float32)
    hits, best = [], -1.0
    for start in range(0, len(train_ids), chunk):
        sims = train_emb[start:start + chunk] @ eval_emb.T
        if sims.size:
            best = max(best, float(sims.max()))
        for i, j in zip(*np.nonzero(sims > threshold)):
            hits.append({"train_id": train_ids[start + i], "eval_id": eval_ids[j],
                         "cos": round(float(sims[i, j]), 4)})
    return hits, best


# --------------------------------------------------------------------------------------
# 5. Waiting out server outages (owner rule R3, used by make_reference and the eval script)
# --------------------------------------------------------------------------------------

OUTAGE_WAIT_CAP_S = 600.0  # longest single wait between tries (10 minutes)
OUTAGE_WAIT_BASE_S = 5.0


def is_transient_error(err):
    """True if `err` (or any error in its cause/context chain) means "the server is down, busy or out of
    credit". The classes are those of cp.clients.classify_error (one table for training and eval): connection
    errors, timeouts, HTTP 408/425/429/5xx, 402 and spending limits, 200 answers with an error body or no
    choices, "no endpoints available". Fatal errors (key rejected, unknown model, malformed request:
    cp.clients.FatalRequestError) are never transient, even if a transient error is further down the chain.

    cp.clients.ChatClient retries a few times and then raises RuntimeError from the last error, so
    the chain is walked to find the original error.
    """
    try:
        from cp.clients import FatalRequestError, is_transient
    except ImportError:  # openai not installed: only the built-in network errors count
        FatalRequestError = ()

        def is_transient(_):
            return False
    seen = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        if FatalRequestError and isinstance(err, FatalRequestError):
            return False
        if isinstance(err, (ConnectionError, TimeoutError)) or is_transient(err):
            return True
        err = err.__cause__ or err.__context__
    return False


def wait_and_retry(fn, *, what, cap_s=OUTAGE_WAIT_CAP_S, base_s=OUTAGE_WAIT_BASE_S, log=None,
                   sleep=None, is_transient=is_transient_error, max_tries=None):
    """Call fn() until it succeeds. Transient errors (is_transient) wait and retry with capped
    exponential backoff (base_s, 2 * base_s, ... up to cap_s), logging every retry. Any other error is
    raised at once. max_tries None means try for as long as it takes (owner rule R3: an outage must
    never turn into a wrong result, only into a wait).
    # GAP: G20k (pause and resume; owner rule R3). The paper says nothing about outages. Waiting
    # instead of stopping changes no result, only how long a run takes.
    """
    import time

    sleep = time.sleep if sleep is None else sleep
    log = (lambda msg: print(msg, flush=True)) if log is None else log
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as err:  # KeyboardInterrupt / SystemExit are not caught
            if not is_transient(err):
                raise
            attempt += 1
            if max_tries is not None and attempt >= max_tries:
                raise
            delay = min(cap_s, base_s * 2.0 ** (attempt - 1))
            log(f"[wait] {what}: server unavailable ({type(err).__name__}: {str(err)[:200]}); "
                f"retry {attempt} in {delay:.0f} s")
            sleep(delay)
