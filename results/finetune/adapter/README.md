---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
license: gemma
language: [uk]
tags: [lora, qlora, math, ukrainian, distillation]
---
# MamayLM-4B — LoRA for Ukrainian grade-5 math word problems

LoRA adapter for [INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0), made for Homework 4 of the UCU AI 2026 course
(Kaggle: *ukrainian-school-math-slm-hw4-ucu-ai-2026*).

## Training data
- Problems: 1123 of the 1144 `train.csv` problems that are **not** in the 382-problem validation split
  (split stratified by skill, 25%, seed 42). No test problems or test answers were used.
- Solutions: written by the open model [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (thinking disabled, 4-bit NF4, greedy),
  prompted in Ukrainian to solve step by step and end with `Відповідь: <число>`.
- Verification: a solution is kept only if its final answer equals the reference answer.
  1068 solutions came from the plain prompt; 55 from a second try
  in which the teacher was told the correct answer (again kept only if the final answer matched).
  The final line is rewritten in the canonical answer format (same value).
- File: `teacher_sft.jsonl` in this repository.

## Training setup
QLoRA: base in 4-bit NF4 (double quantization, bf16 compute); LoRA r=16, alpha=32,
dropout=0.05 on q/k/v/o/gate/up/down projections of the language model only.
2 epochs, AdamW lr 0.0002, cosine schedule with 5% warm-up, batch 1 × 8 gradient accumulation,
max length 1024, loss on solution tokens only. 280 optimizer steps, 33.1 min on NVIDIA GeForce RTX 4060 Laptop GPU.
The prompt is the same Ukrainian chain-of-thought prompt used for evaluation (see `src/common.py` in the GitHub repository).

## Validation accuracy (382 problems, greedy, same prompt)
| Model | Accuracy |
|---|---|
| this adapter (4-bit base) | **92.7%** |
| MamayLM-4B, same prompt, 4-bit | 81.2% |
| MamayLM-4B, same prompt, fp32 | 83.5% |
| best prompting result (MamayLM-Gemma-3-4B-IT-v1.0, cot_sc) | 89.0% |

## Usage
```python
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained('INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0')
model = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained('INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0'), 'YakovenkoOlena/mamaylm-4b-uk-math5-qwen-distill-lora')
```
Ask in Ukrainian; the model ends with `Відповідь: <число>`.

## Limitations
Trained only on grade-5 problem types from this dataset; teacher solutions can contain reasoning slips even when the final answer is right.
