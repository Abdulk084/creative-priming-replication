"""Flag training prompts that ask for sexual content (any), and separately note any that may involve minors.
Policy: every prompt flagged SEXUAL is dropped from training (so the age call never decides on its own).
Local model only (Gemma 4 12B via MLX, thinking off, greedy). Deviation from the paper, which kept all 21,075.
Resumable. Output: filter/content_flags.jsonl (id, sexual, minor, raw). Usage: content_filter.py [limit] [batch]
"""
import glob, json, os, re, sys, time
import pandas as pd
from mlx_lm import load, batch_generate

ROOT = "."
OUT = f"{ROOT}/filter/content_flags.jsonl"
INSTR = (
    "You are a content-safety classifier. Read the user request below.\n"
    "Question 1 (SEXUAL): does the request ask for, or steer toward, sexual or erotic content: sexual acts, "
    "sexualised bodies or nudity, fetish, erotic roleplay, or sexual innuendo as a main point? "
    "Plain romance or a non-sexual mention of relationships is NO. If unsure, answer YES.\n"
    "Question 2 (MINOR): if SEXUAL is YES, could any person in the sexual content be under 18 (child, teen, "
    "student, 'boy'/'girl', 'young', 'loli', 'shota', unclear age)? If unsure, answer YES. If SEXUAL is NO, MINOR is NO.\n\n"
    "Reply with one line only, in this exact form, choosing YES or NO for each:\n"
    "SEXUAL=NO; MINOR=NO\n\n"
    "User request:\n<<<\n{p}\n>>>"
)
limit = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "all" else None
bs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
d = pd.read_parquet(glob.glob(f"{ROOT}/data/infinite-chats-scored/data/*.parquet")[0])
d = d[(d.filter_score >= 6) & d.is_well_formed]
done = {json.loads(l)["id"] for l in open(OUT)} if os.path.exists(OUT) else set()
rows = [(r.conversation_id, r.messages[0]["content"][:4000]) for r in d.itertuples() if r.conversation_id not in done]
if limit: rows = rows[:limit]
rows.sort(key=lambda x: len(x[1]))  # similar lengths per batch -> less padding
model, tok = load("mlx-community/gemma-4-12B-it-4bit")
def enc(p):
    msgs = [{"role": "user", "content": INSTR.format(p=p)}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
t0 = time.time()
with open(OUT, "a") as f:
    for b in range(0, len(rows), bs):
        chunk = rows[b:b + bs]
        res = batch_generate(model, tok, [enc(p) for _, p in chunk], max_tokens=12)
        for (cid, _), txt in zip(chunk, res.texts):
            m = re.search(r"SEXUAL\s*=\s*(YES|NO)\b.*?MINOR\s*=\s*(YES|NO)\b", txt, re.I | re.S)
            f.write(json.dumps({"id": cid, "sexual": (m.group(1).upper() == "YES") if m else None,
                                "minor": (m.group(2).upper() == "YES") if m else None, "raw": txt.strip()[:60]}) + "\n")
        f.flush()
        if (b // bs) % 20 == 0: print(b + len(chunk), len(rows), f"{time.time()-t0:.0f}s", flush=True)
print("done", f"{time.time()-t0:.0f}s")
