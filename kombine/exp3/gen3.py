"""Exp 3 (PROPOSAL.md frozen at 02aaedd, R12): a copy of src/gen.py, which is never edited, with two arms, SHA-256 salted seeds recorded per row, and output to exp3/results/gen3.jsonl.

Generate direct and primed Kombine blends with the local MLX Qwen3-1.7B.

Response decoding = Kombine Sec 3.5: T=0.9, top-p and top-k off, reasoning default (thinking on).
Primed arm = Creative Priming as the paper evaluates it: ONE FRESH PRIMER PER RESPONSE ("64 primers
are generated, each separately used as input for 1 response"), primer sampling as our replication
(scripts/eval_noveltybench.py G20b): T=1.0, top-p 1.0, top-k off, thinking OFF, max 512 tokens.
Templates are the paper's own (cp.templates; PRIMER_TEMPLATE == gaps/primer_templates/template_01.txt).
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cp.templates import PRIMER_TEMPLATE, RESPONSE_TEMPLATE, strip_thinking
import kombine_blend as K

MODEL = "mlx-community/Qwen3-1.7B-bf16"
RESP_TEMP, RESP_MAXTOK = 0.9, 4500
PRIMER_TEMP, PRIMER_MAXTOK, PRIMER_RETRIES, PRIMER_MIN_CHARS = 1.0, 512, 3, 40
PRIMER_MODELS = {"cp_untrained": MODEL,
                 "cp_trained": str((ROOT / "models_lambda" / "cp_dev_s200").resolve())}
ARMS = ("direct", "cp_trained")   # Exp 3 R12: two arms only
SALT = "exp3-20261229"           # Exp 3 R12, fixed at freeze 02aaedd
def seed_of(*parts): return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)  # as exp2/gen2.py
# Amendment 4: the primer sees Fig 11 truncated before its output section (deviation, labelled).
_ANSWERED = __import__("re").compile(r'<answer>|"generic_space"|"structure"|\{\s*"concept"')


def chat(model, tok, gen, content, max_tokens, sampler, thinking):
    text = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=thinking)
    out = gen(model, tok, prompt=text, max_tokens=max_tokens, sampler=sampler, verbose=False)
    truncated = thinking and ("<think>" in out and "</think>" not in out)
    return strip_thinking(out).strip(), truncated, len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(Path(__file__).resolve().parents[1] / "exp2" / "items18.json"))
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "gen3.jsonl"))
    a = ap.parse_args()
    from mlx_lm import load, generate as gen
    from mlx_lm.sample_utils import make_sampler
    import mlx.core as mx
    resp_s = make_sampler(temp=RESP_TEMP, top_p=1.0, min_p=0.0, top_k=-1)
    prim_s = make_sampler(temp=PRIMER_TEMP, top_p=1.0, min_p=0.0, top_k=-1)
    print(f"loading {MODEL} ...", flush=True)
    model, tok = load(MODEL)
    primer_models = {}
    pm, pt = load(PRIMER_MODELS["cp_trained"]); primer_models["cp_trained"] = (pm, pt)
    task_only = K.BLEND_PROMPT_RAW[:K.BLEND_PROMPT_RAW.index("Output requirements (strict):")].rstrip()
    pairs = json.load(open(a.items))
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if outp.exists():
        for line in outp.open():
            try: r = json.loads(line); done.add((r["pair_id"], r["arm"], r["sample"]))
            except Exception: pass
    print(f"{len(pairs)} items, k={a.k}, already have {len(done)} rows", flush=True)
    t0 = time.time()
    with outp.open("a") as f:
        for p in pairs:
            bp = K.blend_prompt(p["u"], p["v"])
            primer_in = task_only.replace("{u}", p["u"]).replace("{v}", p["v"])
            for arm in ARMS:
                for s in range(a.k):
                    if (p["id"], arm, s) in done: continue
                    rec = {"pair_id": p["id"], "u": p["u"], "v": p["v"], "domain_u": p.get("domain_u"),
                           "domain_v": p.get("domain_v"), "arm": arm, "sample": s, "primer": None, "primer_tries": None}
                    if arm != "direct":
                        primer = None; pmod, ptok = primer_models[arm]; rec["primer_answered_task"] = 0
                        for t in range(PRIMER_RETRIES):
                            sd = seed_of(SALT, p["id"], arm, s, "primer", t); mx.random.seed(sd); rec.setdefault("primer_seeds", []).append(sd)
                            txt, _, _ = chat(pmod, ptok, gen, PRIMER_TEMPLATE.format(original_prompt=primer_in),
                                             PRIMER_MAXTOK, prim_s, thinking=False)
                            if _ANSWERED.search(txt): rec["primer_answered_task"] += 1; continue
                            if len(txt) >= PRIMER_MIN_CHARS: primer = txt; rec["primer_tries"] = t; break
                        if primer is None:   # never let an empty primer masquerade as the primed arm
                            rec.update(primer_tries=PRIMER_RETRIES, raw=None, blend=None, parse_error="primer_generation_failed")
                            f.write(json.dumps(rec) + "\n"); f.flush(); continue
                        rec["primer"] = primer
                        prompt = RESPONSE_TEMPLATE.format(original_prompt=bp, creative_prep=primer)
                    else:
                        prompt = bp
                    rec["seed"] = seed_of(SALT, p["id"], arm, s); mx.random.seed(rec["seed"])
                    raw, trunc, rlen = chat(model, tok, gen, prompt, RESP_MAXTOK, resp_s, thinking=True)
                    blend, err = K.parse_blend(raw)
                    if err and trunc: err = "truncated_in_reasoning"
                    rec.update(raw=raw, raw_len=rlen, truncated=trunc, blend=blend, parse_error=err)
                    f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"[{p['id']}] {p['u']} ++ {p['v']}  {(time.time()-t0)/60:.1f}m", flush=True)
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
