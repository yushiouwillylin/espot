---
library_name: peft
base_model: Qwen/Qwen2.5-3B-Instruct
tags: [lora, distributional-alignment, energy-score, grpo]
license: other   # TODO(authors): set before making the repo public; the base model's license applies
---

# ESPOT LoRA adapters for Qwen2.5-3B-Instruct (Goodreads reviews)

LoRA adapters from the paper's replicate study: Qwen2.5-3B-Instruct fine-tuned to generate book
reviews (a rating group and a review text, as JSON) whose distribution matches each book's human
reviews. Models are named by SFT epochs + ESPOT epochs.

TODO(authors): paper title, authors, link, citation.

## Layout

`<arm>/rep<NN>/<checkpoint>/` with `adapter_config.json`, `adapter_model.safetensors` and
`provenance.json` (run name, seeds, commit marker with sha256, and for 2+0 / 3+0 the start
adapter's hash and the restarted schedule).

| Checkpoint | Training |
|---|---|
| `sft1_espot0` | 1 epoch SFT |
| `sft1_espot1` | 1 epoch SFT, then 1 epoch ESPOT (midpoint of the 2-epoch ESPOT schedule) |
| `sft1_espot2` | 1 epoch SFT, then 2 epochs ESPOT (the paper's SFT + ESPOT) |
| `sft2_espot0` | `sft1_espot0` plus 1 more SFT epoch (fresh optimizer, lr restarted) |
| `sft3_espot0` | `sft2_espot0` plus 1 more SFT epoch (fresh optimizer, lr restarted) |

`full64` = stratified sample of 3,000 training books, 64 complete reviews per book. `rep01`-`rep10`
are independent replicates (LoRA init, data order, dropout and rollout seeds).

## LoRA

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-3B-Instruct, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, bf16 |
| Rank r / alpha | 8 / 16 (scaling 2) |
| Target modules | `q_proj`, `v_proj` in all 36 decoder layers |
| Dropout | 0.05 during SFT; disabled during ESPOT |
| Bias | none; PEFT default init (A Kaiming-uniform, B zero) |
| Trainable parameters | 1,843,200 (about 0.06% of the base model), stored in fp32 (7.4 MB) |
| Library | PEFT 0.18.0, Transformers 4.56.2, TRL 0.21.0 |

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct",
                                            revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
                                            torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "<this repo>", subfolder="full64/rep01/sft1_espot2")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
```

No training data is included. The prompt format is in the code repository (`src/gda/prompts.py`).
