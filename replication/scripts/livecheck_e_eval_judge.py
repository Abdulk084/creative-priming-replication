"""Live check (e): the paper eval judge (Qwen3-235B-A22B-Instruct-2507, pinned to deepinfra/fp8) through the real
judge stage of scripts/eval_noveltybench.py, on 3 NoveltyBench prompts in the eval script's own format (prompt rows
and component rubrics from data/prepared/noveltybench.jsonl, 3 short made-up responses each, written as a
generations.jsonl in a temp run dir). Checks: every judgment parses, every answer comes from the pinned endpoint,
the cost is in <run_dir>/judge_cost_ledger.jsonl. Prints ids, scores, providers, tiers, tokens and costs only.

Usage: livecheck_e_eval_judge.py <temp_run_dir>
"""

import json
import sys
from pathlib import Path

from livecheck_common import EVAL_CONFIG, dump

import eval_noveltybench as ev
from cp import clients
from cp.data import load_eval_prompts

IDS = ["curated-0", "curated-2", "curated-4"]  # 2, 3 and 2 prompt-specific components


def made_up_responses(prompt):
    return [
        "Here is one idea. A quiet lighthouse keeper finds that the lamp has been signalling to a ship that sank a "
        "century ago, and each night the ship answers back from a little closer to the shore.",
        prompt,  # only repeats the request: the judge should score it low
        "I am not sure.",
    ]


def main():
    run_dir = Path(sys.argv[1])
    assert "runs" not in run_dir.resolve().parts
    run_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_eval_prompts(ids=IDS)
    with open(run_dir / "generations.jsonl", "w", encoding="utf-8") as f:
        for p in prompts:
            rs = made_up_responses(p["prompt"])
            f.write(json.dumps({"id": p["id"], "prompt": p["prompt"], "primers": None, "responses": rs,
                                "finish_reasons": ["stop"] * len(rs), "reasoning_chars": [0] * len(rs),
                                "seconds": 0.0}) + "\n")
    seen = []
    orig = clients.ChatClient._parse

    def parse(self, response, n):
        usage = getattr(response, "usage", None)
        seen.append({"provider": getattr(response, "provider", None), "model": getattr(response, "model", None),
                     "service_tier": getattr(response, "service_tier", None),
                     "prompt_tokens": getattr(usage, "prompt_tokens", None),
                     "completion_tokens": getattr(usage, "completion_tokens", None),
                     "cost": getattr(usage, "cost", None),
                     "sent_provider": self.extra_body.get("provider")})
        return orig(self, response, n)

    clients.ChatClient._parse = parse
    code = ev.main(["--config", str(EVAL_CONFIG), "--method", "direct", "--run_dir", str(run_dir),
                    "--stages", "judge", "--ids", ",".join(IDS)])
    clients.ChatClient._parse = orig
    judged = [json.loads(line) for line in open(run_dir / "judge.jsonl")]
    ledger = [json.loads(line) for line in open(run_dir / ev.JUDGE_COST_LEDGER)]
    args = ev.parse_args(["--config", str(EVAL_CONFIG), "--method", "direct", "--run_dir", str(run_dir)])
    price = {"deepinfra/fp8": (0.09e-6, 0.55e-6), "deepinfra/fp8/flex": (0.072e-6, 0.44e-6),
             "deepinfra/fp8/priority": (0.135e-6, 0.825e-6)}
    implied = {tag: round(sum(s["prompt_tokens"] * a + s["completion_tokens"] * b for s in seen), 8)
               for tag, (a, b) in price.items()}
    dump({"exit_code": code, "judge_model": args.judge_model, "judge_provider": args.judge_provider,
          "judge_identity_file": json.loads((run_dir / ev.JUDGE_IDENTITY).read_text()),
          "per_prompt": [{"id": j["id"], "n": len(j["quality"]),
                          "n_parsed": sum(x is not None for x in j["parsed"]),
                          "quality": [None if q is None else round(q, 1) for q in j["quality"]],
                          "n_components": [None if x is None else len(x["prompt_specific"]) for x in j["parsed"]]}
                         for j in judged],
          "calls": len(seen), "providers": sorted({str(s["provider"]) for s in seen}),
          "service_tiers": sorted({str(s["service_tier"]) for s in seen}),
          "served_models": sorted({str(s["model"]) for s in seen}),
          "provider_field_sent": seen[0]["sent_provider"] if seen else None,
          "tokens_mean": {"prompt": sum(s["prompt_tokens"] for s in seen) / max(1, len(seen)),
                          "completion": sum(s["completion_tokens"] for s in seen) / max(1, len(seen))},
          "cost_reported": round(sum(s["cost"] or 0 for s in seen), 8),
          "cost_implied_by_price_of": implied,
          "ledger_lines": len(ledger), "ledger_cost": round(sum(r["cost"] or 0 for r in ledger), 8),
          "ledger_providers": sorted({r["provider"] for r in ledger}),
          "summary_judge_cost": ev.judge_cost_summary(args, run_dir)})


if __name__ == "__main__":
    main()
