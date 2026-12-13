---
title: Homework 4 -- Ukrainian Grade-5 Math with Small Open LLMs
author: Olena Yakovenko
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Task and data

The model must answer Ukrainian grade-5 math word problems with one number in the canonical format (`1220`, `17.7`, `9/10`); the metric is exact-match accuracy. `train.csv` has 1,526 problems (29 skills, 15–60 per skill) with the answer, intermediate `steps`, `hints` and `typical_errors`; `test.csv` has 3,561 problems with only `skill`, `skill_title` and `statement`. Answers are integers (89.5%), decimals (8.9%) or fractions (1.6%). Only Gemma-3-4B-it and MamayLM-Gemma-3-4B-IT-v1.0 may produce answers.

**Validation.** All comparisons use one fixed split: 25% of `train.csv`, stratified by skill, seed 42 — **382 problems** (`results/val_ids.csv`). Few-shot examples and fine-tuning data come only from the other 1,144 problems. With n = 382 the 95% interval is about ±3 pp, so smaller differences are not significant.

**Pipeline** (`src/common.py`, `src/generate.py`). Prompts are in Ukrainian and end with `Відповідь: <число>`. The parser takes the first number after the last «Відповідь», handles `\frac{a}{b}`, thousand separators and decimal commas, and normalizes to the canonical form. Generation: `transformers`, greedy, fp32 weights split over Kaggle's 2×T4 (T4 has no bf16 and Gemma 3 overflows in fp16), batches capped by tokens, a 4-problem smoke test before each run, results cached per strategy.

## Prompting

Both models were run with 7 strategies on the same split (Table A1, Figure 1). The best greedy result is Gemma few-shot CoT, **87.2%**; the best overall is MamayLM CoT + self-consistency, **89.0%**.

- **Reasoning matters most:** CoT adds 12–15 pp over answer-only; voting over 5 samples adds another 5–8 pp.
- **Few-shot helps Gemma (+6.8) but hurts MamayLM (−6.0).** Our examples are short (hint + intermediate values + answer); MamayLM copies that brevity (answers shrink from 337 to 125 characters) and skips the written computation.
- **Tool use failed** — an unsuccessful experiment. The prompt told the model to use `fractions.Fraction`; Gemma then used it in every program, built it from float literals in 43 programs (40 of them wrong) and called non-existent methods such as `Fraction.quo` in 20, so 15.2% of its programs crashed or printed nothing (Figure 6).
- **Per skill** (Figure 4): weakest are rounding (N-ROUND 33–67%; the model rounds to the wrong digit, 99432 → 99400), multi-digit subtraction (N-SUB-MULTI 40–73%; 520 − 133 → «1»), and fractions (F-REDUCE, F-MIXED, where it answers a neighbouring question: the reduced fraction instead of the factor, the whole mixed number instead of its fractional part).
- **Error types** (Figure 6): most errors are plain wrong values; only 1–3% match a listed `typical_errors` value and 0.3% are format errors, so the parser is not the bottleneck.

## Fine-tuning

**Data (distillation from Qwen3-4B).** Qwen3-4B (thinking off, 4-bit) solved the 1,144 non-validation train problems step by step in Ukrainian. A solution was kept only if its final answer equalled the reference: 1,068 passed; for the 76 failures a second prompt gave the teacher the correct answer, and 55 more passed the same check. Total **1,123 verified solutions** (`results/finetune/teacher_sft.jsonl`); the final line is rewritten in canonical format.

**Training.** QLoRA SFT of MamayLM-4B on an RTX 4060 Laptop GPU (8 GB): 4-bit NF4 base, bf16 compute; LoRA r = 16, α = 32, dropout 0.05 on q/k/v/o/gate/up/down of the language model only (29.8 M trainable parameters, 0.69%); 2 epochs, AdamW lr 2e-4, cosine schedule, batch 1 × 8 accumulation, loss on solution tokens only, same `cot` prompt as in evaluation. 280 steps in 33 min; loss 0.58 → 0.09 (Figure 7).

**Result** (same split, same prompt, greedy):

| Model | Val acc |
|---|---|
| MamayLM base, 4-bit (control) | 81.2% |
| MamayLM base, fp32 | 83.5% |
| best prompting: MamayLM CoT + self-consistency (5 samples) | 89.0% |
| **MamayLM + LoRA, 4-bit, one sample** | **92.7%** (95% CI 89.6–94.9) |

Fine-tuning adds **+11.5 pp** over the same 4-bit model and beats the best prompting result with one sample instead of five. The largest gains are exactly the documented weak spots (Figure 5): N-SUB-MULTI +60, F-MIXED +38, F-REDUCE +36, D-SUB +33, N-GCD +31 pp; small losses on G-PERIM (−25, one of 4 problems: a looping output), MOTION and N-DIVTEST (−13). Rounding did not improve. Model: [YakovenkoOlena/mamaylm-4b-uk-math5-qwen-distill-lora](https://huggingface.co/YakovenkoOlena/mamaylm-4b-uk-math5-qwen-distill-lora) (adapter, model card, training data).

## Majority vote and final submissions

The runs make different mistakes: of 382 validation problems all four runs are wrong on only 3 (Figure 8). A per-problem majority vote over answers produced by the allowed models (ties → the fine-tuned model; `src/vote.py`) gives:

| Submission | Runs | Val acc | Public LB |
|---|---|---|---|
| `gemma_fewshot_cot.csv` | Gemma few-shot CoT | 87.2% | 0.868 |
| `mamaylm_lora_cot.csv` | MamayLM + LoRA | 92.7% | 0.930 |
| `vote3.csv` | LoRA + Gemma few-shot + MamayLM tool use | 95.5% | 0.960 |
| **`vote4.csv`** | **+ MamayLM CoT** | **97.1%** | **0.970** |

**Selected final submissions: `submissions/vote4.csv` and `submissions/mamaylm_lora_cot.csv`** (the single fine-tuned model, in case cross-model voting is not accepted). Validation matched the public leaderboard within 0.5 pp (Figure 3). Caveat: the vote members were chosen on the same validation split, so its 97.1% is slightly optimistic.

## Unsuccessful attempts

- **vLLM** would not start Gemma 3 on T4: its default attention kernel needs 80 KB of shared memory (T4 has 64 KB) and the FlexAttention backend ran out of memory. We switched to `transformers` (about 10 h for the whole prompting grid).
- **First overnight run:** out-of-memory on CoT (48 prompts × 768 tokens in fp32) → batches capped by a token budget that halves on OOM. Second run: killed at Kaggle's 12 h limit because the deadline was checked only between strategies → now also checked inside generation.
- **Tool use** prompt (above) and **few-shot for MamayLM** lowered accuracy.

## Reproduce

`notebooks/01_prompting_eval.ipynb` and `03_test_predictions.ipynb` on Kaggle (GPU T4 ×2, Internet, secret `HF_TOKEN`); `notebooks/02_finetune_lora.ipynb` locally (`pip install -r requirements.txt`, competition CSVs in `data/`). Then `python src/vote.py submissions/vote4.csv submissions/mamaylm_lora_cot.csv submissions/gemma_fewshot_cot.csv submissions/mamaylm_cot.csv submissions/mamaylm_tool_code.csv`. Predictions and logs of every run are in `results/`.

## Appendix

**Table A1.** Validation accuracy, %, 382 problems.

| Strategy | Gemma-3-4B | MamayLM-4B |
|---|---|---|
| zero-shot (answer only) | 68.8 | 68.8 |
| chain of thought (CoT) | 80.4 | 83.5 |
| few-shot CoT (3 same-skill examples from train) | **87.2** | 77.5 |
| plan-then-solve | 86.1 | 79.8 |
| tool use: model writes Python, we execute it | 59.9 | 74.1 |
| tool use + self-consistency (5 samples, T = 0.7) | 68.8 | 77.5 |
| CoT + self-consistency (5 samples, T = 0.7) | 88.7 | **89.0** |



![Figure 1. Validation accuracy of all prompting strategies for both models.](images/fig1_prompting_strategies.png)

![Figure 2. From prompting to fine-tuning to voting, with 95% intervals.](images/fig2_main_results.png)

![Figure 3. Validation accuracy vs public leaderboard for the four submissions.](images/fig3_val_vs_public.png)

![Figure 4. Accuracy per skill for the main configurations.](images/fig4_accuracy_per_skill.png)

![Figure 5. Per-skill change from fine-tuning (same prompt, MamayLM).](images/fig5_finetune_gain_per_skill.png)

![Figure 6. Error types on the validation split.](images/fig6_error_types.png)

![Figure 7. Training loss of the QLoRA SFT run.](images/fig7_training_loss.png)

![Figure 8. How many of the four voting runs are right on each validation problem.](images/fig8_vote_agreement.png)
