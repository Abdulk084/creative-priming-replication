"""Experiment 2: original vs no_example vs swapped Fig 11 prompt. No primers. Stable seeds stored per row."""
import argparse, hashlib, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; KOM = HERE.parent; ROOT = KOM.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(KOM / "src"))
from cp.templates import strip_thinking
import kombine_blend as K
MODEL = "mlx-community/Qwen3-1.7B-bf16"; TEMP, MAXTOK = 0.9, 4500
ARMS = ("original", "no_example", "swapped")
PROMPTS = {a: (HERE / f"prompt_{a}.txt").read_text() for a in ARMS}
def seed_of(*parts): return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--items", default=str(HERE / "items18.json"))
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--out", default=str(HERE / "results" / "gen2.jsonl"))
    a = ap.parse_args()
    from mlx_lm import load, generate as gen
    from mlx_lm.sample_utils import make_sampler
    import mlx.core as mx
    sampler = make_sampler(temp=TEMP, top_p=1.0, min_p=0.0, top_k=-1)
    model, tok = load(MODEL); items = json.load(open(a.items))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in out.open():
            try: r = json.loads(l); done.add((r["pair_id"], r["arm"], r["sample"]))
            except Exception: pass
    print(f"{len(items)} items x {len(ARMS)} arms x k={a.k}; have {len(done)}", flush=True); t0 = time.time()
    with out.open("a") as f:
        for it in items:
            for s in range(a.k):
                for arm in ARMS:   # interleaved
                    if (it["id"], arm, s) in done: continue
                    prompt = PROMPTS[arm].replace("{u}", it["u"]).replace("{v}", it["v"])
                    sd = seed_of(it["id"], arm, s); mx.random.seed(sd)
                    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, enable_thinking=True)
                    o = gen(model, tok, prompt=text, max_tokens=MAXTOK, sampler=sampler, verbose=False)
                    trunc = "<think>" in o and "</think>" not in o
                    raw = strip_thinking(o).strip(); blend, err = K.parse_blend(raw)
                    if err and trunc: err = "truncated_in_reasoning"
                    f.write(json.dumps({"pair_id": it["id"], "u": it["u"], "v": it["v"], "arm": arm, "sample": s, "seed": sd,
                        "raw": raw, "raw_len": len(o), "truncated": trunc, "blend": blend, "parse_error": err}) + "\n"); f.flush()
            print(f"[{it['id']}] {it['u']} ++ {it['v']}  {(time.time()-t0)/60:.1f}m", flush=True)
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)
if __name__ == "__main__": main()
