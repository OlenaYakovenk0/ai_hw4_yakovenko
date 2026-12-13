---
title: Homework 4 — Ukrainian Grade-5 Math with Small Open LLMs
author: Olena Yakovenko
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## 1. Задача та дані

**Мета:** покращити розв’язування українських математичних задач за 5 клас моделями Gemma-3-4B-it та MamayLM-Gemma-3-4B-IT-v1.0 (Gemma, додатково навчена на українській). Метрика — exact-match accuracy: частка правильних числових відповідей у канонічному форматі.

**Дані:** 1526 train, 3561 test, 29 skills. Стратифікований split (25% кожного skill, seed 42): 382 validation, 1144 training pool. Усі методи порівнюються на однаковому validation; few-shot та навчання використовують лише pool.

| Поля | Використання |
|---|---|
| `id`, `skill` | Ідентифікація, вибір прикладів, split та аналіз по темах |
| `skill_title`, `statement` | Тема й умова в промпті |
| `answer` | Еталон оцінювання, відповіді прикладів і перевірка розв’язків учителя |
| `hints`, `steps` | Пояснення та проміжні числа у few-shot прикладах із pool |
| `typical_errors` | Класифікація помилок, не інпут моделі |

**Пайплайн:** CSV → промпт → chat template → токенізація → генерація → витяг числа після останнього «Відповідь» (інакше останнього числа в тексті) → нормалізація (`3,50 → 3.5`, `2/4 → 1/2`) → accuracy або submission. Код: `src/common.py`, `src/generate.py`.

## 2. Prompting — без зміни ваг

| Стратегія | Що робимо | Gemma, % | MamayLM, % |
|---|---|---:|---:|
| Zero-shot | Лише число | 68.8 | 68.8 |
| CoT (Chain of Thought) | Розв’язання крок за кроком | 80.4 | 83.5 |
| Few-shot CoT | 3 приклади того самого skill із pool, потім нова задача | **87.2** | 77.5 |
| Plan-then-solve | План, обчислення, перевірка | 86.1 | 79.8 |
| Tool use | Модель пише Python, виконуємо код, читаємо stdout | 59.9 | 74.1 |
| Tool + SC | 5 варіантів коду, голосування | 68.8 | 77.5 |
| CoT + SC | 5 розв’язків, голосування | 88.7 | **89.0** |

**Self-consistency (SC):** 5 генерацій із temperature 0.7, top-p 0.95; беремо найчастішу валідну відповідь. Інші стратегії — одна greedy-генерація.

**Висновки (рис. 1, 4, 6):** CoT додає 11.6–14.7 п.п. відносно zero-shot. Few-shot допомагає Gemma, але шкодить MamayLM (−6 п.п. проти CoT); відповіді стають коротшими (337 → 125 символів), імовірно через копіювання стислих прикладів. Tool use невдалий через помилки з `Fraction` (15.2% code errors у Gemma). Слабкі теми — округлення, багатоцифрове віднімання, дроби. Форматні помилки становлять лише 0.3% у текстових стратегіях.

## 3. Fine-tuning — distillation + QLoRA SFT

**Distillation:** Qwen3-4B — учитель, який генерує навчальні розв’язки; на тесті працюють тільки дозволені моделі. Qwen (4-bit, thinking off) розв’язав 1144 задачі pool: 1068 пройшли перевірку фінального числа. Для 76 невдалих задач учитель отримав відому train-відповідь; ще 55 пройшли фільтрацію. Разом **1123 розв’язки**. Перевірка фінальної відповіді не гарантує правильності всіх проміжних кроків.

**SFT (Supervised Fine-Tuning):** MamayLM навчається відтворювати розв’язання учителя; loss лише на токенах відповіді. **QLoRA:** заморожена база у 4-bit NF4, обчислення bf16; тренуємо адаптери r=16, α=32, dropout=0.05 у q/k/v/o/gate/up/down мовної частини (29.8 млн, 0.69% параметрів). RTX 4060 8 GB; 2 епохи, AdamW, lr=2e-4, cosine schedule, 5% warm-up, batch 1 × 8 accumulation, max length 1024. 280 кроків, 33 хв; training loss 0.58 → 0.09.

| Конфігурація | Val accuracy |
|---|---:|
| MamayLM 4-bit CoT — контроль | 81.2% |
| MamayLM fp32 CoT | 83.5% |
| MamayLM CoT + SC (5 генерацій) | 89.0% |
| **MamayLM 4-bit + LoRA CoT (1 генерація)** | **92.7%** |

**Ефект:** +11.5 п.п. проти 4-bit контролю; +3.7 п.п. проти найкращого prompting. Проти fp32 CoT: багатоцифрове віднімання +60 п.п., мішані числа +38, скорочення дробів +36, НСД +31; округлення залишається на 47% (рис. 5).

[Hugging Face: LoRA adapter, model card та навчальні дані](https://huggingface.co/YakovenkoOlena/mamaylm-4b-uk-math5-qwen-distill-lora).

## 4. Ensemble — фінальні результати

Голосуємо за вже згенеровані числа для кожного id. При нічиїй перемагає перший файл серед лідерів (LoRA має пріоритет). Різні прогони помиляються на різних задачах: усі чотири неправильні лише на 3 із 382 задач.

| Submission | Склад | Val | Public LB |
|---|---|---:|---:|
| `gemma_fewshot_cot.csv` | Gemma few-shot | 87.2% | 0.868 |
| **`mamaylm_lora_cot.csv`** | LoRA | **92.7%** | **0.930** |
| `vote3.csv` | LoRA + Gemma few-shot + MamayLM tool | 95.5% | 0.960 |
| **`vote4.csv`** | vote3 + MamayLM CoT | **97.1%** | **0.970** |

**Обрані сабміти:** `submissions/vote4.csv` та `submissions/mamaylm_lora_cot.csv` (одна модель, якщо ансамбль не зарахують). Склад ансамблю обрано на тому самому val, тому оцінка може бути оптимістичною. Код відкидає всі `0` як відсутню відповідь, включно з потенційно правильними нулями. Private LB не наведено.

## 5. Невдалі спроби та відтворення

vLLM не запустився на T4 (ліміт shared memory, FlexAttention OOM). Перейшли на transformers, fp32 на 2×T4 (немає bf16, fp16 давав некоректні результати). OOM виправили динамічним бюджетом токенів; дедлайн перевіряється всередині генерації, завершені стратегії кешуються. Prompting grid — близько 10 год. Few-shot для MamayLM і tool use для Gemma погіршили accuracy.

**Запуск:** `notebooks/01_prompting_eval.ipynb`, `03_test_predictions.ipynb` на Kaggle (T4×2, Internet, HF_TOKEN); `notebooks/02_finetune_lora.ipynb` локально (`pip install -r requirements.txt`, CSV у `data/`). Результати — `results/`. Голосування:

```bash
python src/vote.py submissions/vote4.csv submissions/mamaylm_lora_cot.csv submissions/gemma_fewshot_cot.csv submissions/mamaylm_cot.csv submissions/mamaylm_tool_code.csv
```

## Appendix — графіки та пояснення

![Figure 1. Prompting accuracy.](images/fig1_prompting_strategies.png)

**Рис. 1.** Сім стратегій на обох моделях. CoT + SC — найкращий prompting; Gemma few-shot — найкраща одинична greedy-генерація без навчання.

![Figure 2. Main results.](images/fig2_main_results.png)

**Рис. 2.** Приріст від prompting до LoRA та ансамблю. Вуса — 95% Wilson CI. Qwen 97.5% — референс на окремій вибірці 203 задач, не пряме порівняння.

![Figure 3. Validation vs public leaderboard.](images/fig3_val_vs_public.png)

**Рис. 3.** Розбіжність val і public LB до приблизно 0.5 п.п. Це підтримує якість split, але не доводить відсутності перенавчання.

![Figure 4. Accuracy per skill.](images/fig4_accuracy_per_skill.png)

**Рис. 4.** Рядки — типи задач; n — кількість задач у val. N-ROUND: неправильний розряд; N-SUB-MULTI: помилки позичання; F-REDUCE/F-MIXED: відповідь на сусіднє питання. У малих групах одна задача може змінити accuracy на 25 п.п.

![Figure 5. Fine-tuning gain.](images/fig5_finetune_gain_per_skill.png)

**Рис. 5.** LoRA мінус базова MamayLM CoT (fp32), у п.п. Найбільший приріст на відніманні та дробах; G-PERIM −25 п.п. відповідає одній задачі з чотирьох.

![Figure 6. Error types.](images/fig6_error_types.png)

**Рис. 6.** Неправильне число домінує над форматними помилками. Typical error — збіг із відомим неправильним числом, а не доказ конкретної причини помилки.

![Figure 7. Training loss.](images/fig7_training_loss.png)

**Рис. 7.** Loss прогнозування наступного токена зменшується. Це training loss; узагальнення оцінюємо окремо за val.

![Figure 8. Agreement of ensemble members.](images/fig8_vote_agreement.png)

**Рис. 8.** Кількість правильних прогнозів серед чотирьох прогонів для кожної задачі. Усі чотири правильні на 214 задачах, усі чотири неправильні лише на 3. Різноманітність помилок пояснює користь голосування.