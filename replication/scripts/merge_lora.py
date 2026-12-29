"""Merge a trained LoRA primer adapter into its base model and save a full Hugging Face checkpoint, so the
trained primer can be served by mlx_lm.server or vLLM (both load HF safetensors directly):

    .venv/bin/python scripts/merge_lora.py runs/cp_small/final runs/cp_small/final_merged
    .venv/bin/python -m mlx_lm server --model runs/cp_small/final_merged --port 8093
    .venv/bin/python scripts/eval_noveltybench.py --method primer --primer_url http://127.0.0.1:8093/v1 ...

(For a quick evaluation without a server, eval_noveltybench.py --primer_backend hf --primer_path <adapter>
loads the adapter directly.)
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = json.loads((Path(args.adapter_dir) / "adapter_config.json").read_text())["base_model_name_or_path"]
    model = AutoModelForCausalLM.from_pretrained(base, dtype=getattr(torch, args.dtype))
    model = PeftModel.from_pretrained(model, args.adapter_dir).merge_and_unload()
    model.save_pretrained(args.out_dir)
    tok_src = args.adapter_dir if (Path(args.adapter_dir) / "tokenizer_config.json").exists() else base
    AutoTokenizer.from_pretrained(tok_src).save_pretrained(args.out_dir)
    print(f"merged {args.adapter_dir} (base {base}) -> {args.out_dir}")


if __name__ == "__main__":
    main()
