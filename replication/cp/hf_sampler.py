"""Local sampling with a Hugging Face causal LM (used to sample primers from a trained checkpoint
without a server). Same interface as ChatClient.texts(conversations, n, **settings).

The checkpoint can be a full model directory / Hub id, or a PEFT LoRA adapter directory (it has an
adapter_config.json): the adapter is loaded on top of its base model and merged for faster sampling.
"""

import json
from pathlib import Path

from cp.clients import default_device
from cp.templates import strip_thinking


class HFSampler:
    def __init__(self, path, device=None, dtype="bfloat16", batch_size=16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or default_device()
        self.batch_size = batch_size
        path = str(path)
        adapter_cfg = Path(path) / "adapter_config.json"
        torch_dtype = getattr(torch, dtype)
        if adapter_cfg.exists():
            from peft import PeftModel

            base = json.loads(adapter_cfg.read_text())["base_model_name_or_path"]
            model = AutoModelForCausalLM.from_pretrained(base, dtype=torch_dtype)
            model = PeftModel.from_pretrained(model, path).merge_and_unload()
            tok_path = path if (Path(path) / "tokenizer_config.json").exists() else base
        else:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch_dtype)
            tok_path = path
        self.model = model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(tok_path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def texts(self, conversations, n=1, temperature=1.0, top_p=1.0, max_tokens=512, thinking=None, top_k=0):
        """n sampled answers (thinking stripped) for each conversation: list of lists of strings."""
        torch = self.torch
        kwargs = {} if thinking is None else {"enable_thinking": bool(thinking)}
        prompts = [
            self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **kwargs)
            for c in conversations
        ]
        flat = [p for p in prompts for _ in range(n)]
        outputs = []
        for start in range(0, len(flat), self.batch_size):
            chunk = flat[start:start + self.batch_size]
            enc = self.tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.inference_mode():
                gen = self.model.generate(
                    **enc, do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k,
                    max_new_tokens=max_tokens, pad_token_id=self.tokenizer.pad_token_id,
                )
            new = gen[:, enc["input_ids"].shape[1]:]
            outputs.extend(strip_thinking(t) for t in self.tokenizer.batch_decode(new, skip_special_tokens=True))
        return [outputs[i * n:(i + 1) * n] for i in range(len(conversations))]
