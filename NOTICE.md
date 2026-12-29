# Third-party material

This repository quotes or contains the following material from others. Everything else is MIT (see LICENSE).

| Material | Where here | Source | Licence |
|---|---|---|---|
| Creative Priming prompt templates (primer, response, primer judge, eval judge and examples) | `replication/paper/source/*.txt`, `replication/gaps/primer_templates/template_01.txt` | Albalak, Gabriel, D'Ambrosio, Lehman, Stanley, "Creative Priming", arXiv 2611.11740 | CC BY 4.0 |
| Kombine blending prompt (Fig 11), and variants of it | `kombine/src/fig11_blend_prompt.txt`, `kombine/exp2/prompt_*.txt` | Schapiro et al., "Measuring Combinatorial Creativity in Large Language Models and Humans", arXiv 2509.21043 | CC BY 4.0 |
| Kombine blend judge prompt (Fig 17) | `kombine/paper/fig17_blend_judge.txt` | same | CC BY 4.0 |
| Kombine Fig 4 item pairs and Table 5 entities | `kombine/src/fig4_items.json`, `kombine/src/table5_entities.json` | same | CC BY 4.0 |
| Quotes from the Kombine paper's scoring description | `kombine/paper/SCORING_SPEC.md` | same | CC BY 4.0 |
| NoveltyBench prompts (curated set of 100), inside the eval generation and judge files | `replication/data/*/*/generations.jsonl.gz`, `judge.jsonl.gz` | `LilaSciences/novelty-bench-llm-judge` on Hugging Face, based on NoveltyBench (Zhang et al.) | MIT |
| Model outputs | `replication/data/`, `kombine/` | Qwen3 models (Apache 2.0); Claude models (Anthropic's terms) | as stated |

Changes: the Kombine prompt variants in `kombine/exp2/` are our edits of the Fig 11 prompt, as described in `kombine/exp2/`.
