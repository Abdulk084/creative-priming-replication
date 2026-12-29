"""Make 100 primers with the untrained Qwen3-1.7B for the grader comparison.
Prompts: 100 random training prompts (paper filter: filter_score >= 6 and is_well_formed), seed 0.
Primer prompt: the authors' published template. Sampling: temp 1.0, top-p 0.9 (paper training setting), thinking off.
"""
import glob, json, re, time
import pandas as pd
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

ROOT = "."
tmpl = open(f"{ROOT}/paper/source/creative_priming_template.txt").read()
d = pd.read_parquet(glob.glob(f"{ROOT}/data/infinite-chats-scored/data/*.parquet")[0])
d = d[(d.filter_score >= 6) & d.is_well_formed].sample(100, random_state=0)
model, tok = load("mlx-community/Qwen3-1.7B-bf16")
sampler = make_sampler(temp=1.0, top_p=0.9)
out = open(f"{ROOT}/calib/primers_100.jsonl", "w")
t0 = time.time()
for i, (_, r) in enumerate(d.iterrows()):
    user = r.messages[0]["content"]
    msgs = [{"role": "user", "content": tmpl.replace("{original_prompt}", user)}]
    p = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    txt = generate(model, tok, prompt=p, max_tokens=512, sampler=sampler)
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    out.write(json.dumps({"id": r.conversation_id, "prompt": user, "primer": txt}) + "\n"); out.flush()
    if i % 10 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
print("done", f"{time.time()-t0:.0f}s")
