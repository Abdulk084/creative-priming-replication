"""Run one candidate primer judge on calib/primers_100.jsonl with the authors' judge template.
Greedy decoding (# GAP: paper does not state judge sampling). Resumable. Usage: run_judge.py <mlx_repo> <tag>
"""
import json, os, sys, time
sys.path.insert(0, ".")
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from cp.judges import primer_judge_messages, parse_primer_judge_scores

ROOT = "."
repo, tag = sys.argv[1], sys.argv[2]
outp = f"{ROOT}/calib/judge_{tag}.jsonl"
done = {json.loads(l)["id"] for l in open(outp)} if os.path.exists(outp) else set()
rows = [json.loads(l) for l in open(f"{ROOT}/calib/primers_100.jsonl")]
model, tok = load(repo)
sampler = make_sampler(temp=0.0)
t0, n_tok = time.time(), 0
with open(outp, "a") as f:
    for i, r in enumerate(rows):
        if r["id"] in done:
            continue
        msgs = primer_judge_messages(r["prompt"], r["primer"])
        p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        txt = generate(model, tok, prompt=p, max_tokens=2048, sampler=sampler)
        n_tok += len(tok.encode(txt))
        s = parse_primer_judge_scores(txt)
        f.write(json.dumps({"id": r["id"], "scores": s, "raw": txt}) + "\n"); f.flush()
        if i % 10 == 0:
            print(tag, i, f"{time.time()-t0:.0f}s", f"{n_tok/max(1e-9,time.time()-t0):.1f} tok/s", flush=True)
print(tag, "done", f"{time.time()-t0:.0f}s")
