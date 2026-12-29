#!/usr/bin/env python3
"""Ceiling check, step 2 of 2: the standard eval (scripts/eval_noveltybench.py, unchanged) with the primers read
from a file written by scripts/ceiling_haiku_primers.py instead of sampled from a primer model.

Every other setting is the paper eval's: our frozen Qwen3-1.7B answers each primer once (temperature 1.0, top-p 1.0,
max 4096 tokens, thinking on and stripped), then the same judge, embedding, clustering and metrics stages.

  .venv/bin/python scripts/ceiling_eval.py --primers_file runs/ceiling_haiku/set64/primers.jsonl \\
      --method primer --run_dir runs/eval/haiku_set64 --reference_run runs/eval/direct \\
      --config configs/eval_paper_judge.yaml --response_url http://127.0.0.1:8090/v1 ...

The primer settings in eval_args.json (primer_url and so on) are unused in such a run; ceiling_info.json in the run
dir says where the primers came from. --cpu_threads N runs the embed and cluster stages on the CPU only (N threads).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_noveltybench as E  # noqa: E402


class FilePrimers:
    """Stands in for the primer sampler: texts(messages_list, n) gives the file's n primers for each prompt."""

    def __init__(self, path, template):
        self.by_input = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                key = E.eval_primer_messages(template, row["prompt"])[-1]["content"]
                self.by_input[key] = row["primers"]

    def texts(self, messages_list, n, **_settings):
        out = []
        for messages in messages_list:
            primers = self.by_input.get(messages[-1]["content"])
            if primers is None or len(primers) < n:
                raise SystemExit(f"primers file has {0 if primers is None else len(primers)} primers for a prompt, "
                                 f"need {n}")
            out.append(list(primers[:n]))
        return out


def main():
    argv = sys.argv[1:]
    if "--primers_file" not in argv:
        raise SystemExit("--primers_file is required")
    i = argv.index("--primers_file")
    primers_file = argv[i + 1]
    argv = argv[:i] + argv[i + 2:]
    if "--cpu_threads" in argv:
        # Embed and cluster on the CPU only, so they never touch the Mac GPU the live LoRA run is using.
        j = argv.index("--cpu_threads")
        threads = int(argv[j + 1])
        argv = argv[:j] + argv[j + 2:]
        import torch

        def _off(orig):
            def no():
                return False
            no.__wrapped__ = orig  # torch and transformers look for it on these two functions
            return no

        torch.backends.mps.is_available = _off(torch.backends.mps.is_available)
        torch.cuda.is_available = _off(torch.cuda.is_available)
        torch.set_num_threads(threads)
    E.make_primer_sampler = lambda args: FilePrimers(primers_file, E.load_primer_template(args.primer_template)[0])
    run_dir = Path(argv[argv.index("--run_dir") + 1])
    run_dir.mkdir(parents=True, exist_ok=True)
    src = Path(primers_file)
    info_file = src.parent / "info.json"
    (run_dir / "ceiling_info.json").write_text(json.dumps({
        "primers_file": str(src), "primer_source": json.loads(info_file.read_text()) if info_file.exists() else None,
        "note": "primers read from a file (ceiling check, not in the paper); primer_* settings in eval_args.json unused",
    }, indent=2))
    return E.main(argv)


if __name__ == "__main__":
    sys.exit(main())
