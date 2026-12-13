"""Run prompting strategies for one model on the validation split (or test) with transformers.
fp32 weights split over the available GPUs (T4 has no bf16; Gemma 3 overflows in fp16).
One JSONL per strategy in --out; finished strategies are skipped, so a rerun resumes.
Exit code 3: the smoke test failed (empty or garbled output)."""
import argparse, json, os, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import pandas as pd
from common import STRATEGIES, build_conv, extract_answer, run_codes, vote, error_type, make_split

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
p.add_argument('--strategies', default=','.join(STRATEGIES))
p.add_argument('--split', choices=['val', 'test'], default='val')
p.add_argument('--val_frac', type=float, default=0.25)
p.add_argument('--limit', type=int, default=0)
p.add_argument('--deadline', type=float, default=1e18)
p.add_argument('--adapter', default='')  # optional LoRA adapter (HF repo id or local path)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
tag = a.model.split('/')[-1] + ('-LoRA' if a.adapter else '')

train = pd.read_csv(f'{a.data}/train.csv', dtype=str)
pool, val = make_split(train, a.val_frac)
df = val if a.split == 'val' else pd.read_csv(f'{a.data}/test.csv', dtype=str)
if a.limit:
    df = df.head(a.limit)
todo = [s for s in a.strategies.split(',') if not os.path.exists(f'{a.out}/{tag}__{s}__{a.split}.jsonl')]
if not todo:
    sys.exit(0)

def load_generator(model, tok_budget=24000):
    import torch, transformers as T
    from tqdm.auto import tqdm
    tok = T.AutoTokenizer.from_pretrained(model)
    tok.padding_side = 'left'
    try:
        m = T.AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32, device_map='auto')
    except ValueError:
        m = T.AutoModelForImageTextToText.from_pretrained(model, dtype=torch.float32, device_map='auto')
    if a.adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, a.adapter)
    m.eval()
    def gen(convs, n, temp, max_tokens):
        nonlocal tok_budget
        texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
        lens = [len(tok(t, add_special_tokens=False).input_ids) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: lens[i])
        out, s = [None] * len(texts), 0
        bar = tqdm(total=len(texts), mininterval=60)
        while s < len(order):
            if time.time() > a.deadline:  # don't let one long strategy run past Kaggle's 12 h kill
                raise TimeoutError('deadline reached mid-strategy')
            # fp32 KV cache is ~0.3 MB/token: cap tokens per batch instead of rows (48 rows x 768 OOMed)
            b = max(1, tok_budget // (n * (lens[order[min(s + 63, len(order) - 1)]] + max_tokens)))
            idx = order[s:s + b]
            enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, add_special_tokens=False).to(m.device)
            try:
                with torch.no_grad():
                    g = m.generate(**enc, max_new_tokens=max_tokens, do_sample=temp > 0,
                                   temperature=temp if temp else None, top_p=0.95 if temp else None, top_k=None,
                                   num_return_sequences=n, pad_token_id=tok.pad_token_id)
            except torch.OutOfMemoryError:
                del enc
                torch.cuda.empty_cache()
                if b == 1:
                    raise
                tok_budget //= 2
                print(f'OOM -> tok_budget={tok_budget}', flush=True)
                continue
            dec = tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
            for j, i in enumerate(idx):
                out[i] = dec[j * n:(j + 1) * n]
            if (s + len(idx)) * 10 // len(order) > s * 10 // len(order):
                print(f'[progress] {s + len(idx)}/{len(order)}', flush=True)
            s += len(idx)
            bar.update(len(idx))
        return out
    return gen

t0 = time.time()
gen = load_generator(a.model)
print(f'[{tag}] loaded in {time.time() - t0:.0f}s', flush=True)

# smoke test: catches empty or garbled output before spending hours
smoke = gen([[{'role': 'user', 'content': f'Скільки буде {x} + {x}? Відповідь: <число>'}] for x in (2, 7, 15, 40)], 1, 0.0, 64)
print('smoke:', [o[0][:60] for o in smoke], flush=True)
if sum(extract_answer(o[0]) == str(2 * x) for o, x in zip(smoke, (2, 7, 15, 40))) < 3:
    print('Backend output looks broken -> exit 3', flush=True)
    sys.exit(3)

rows = df.to_dict('records')
for name in todo:
    if time.time() > a.deadline:
        print(f'[{tag}] deadline reached, skipping {name}', flush=True)
        continue
    base, kind, n, temp, max_tokens = STRATEGIES[name]
    t0 = time.time()
    outs = gen([build_conv(base, r, pool) for r in rows], n, temp, max_tokens)
    res = []
    for r, o in zip(rows, outs):
        if kind == 'code':
            ex = run_codes(o)
            answers, errs = [x[0] for x in ex], [x[1] for x in ex]
        else:
            answers, errs = [extract_answer(t) for t in o], []
        rec = dict(id=r['id'], skill=r['skill'], model=tag, strategy=name, kind=kind,
                   outputs=o, answers=answers, exec_errors=errs, pred=vote(answers))
        if a.split == 'val':
            rec.update(gold=r['answer'], typical_errors=r['typical_errors'])
            rec['err'] = error_type(rec)
            rec['correct'] = rec['err'] == 'correct'
        res.append(rec)
    pd.DataFrame(res).to_json(f'{a.out}/{tag}__{name}__{a.split}.jsonl', orient='records', lines=True, force_ascii=False)
    acc = f'acc={pd.DataFrame(res).correct.mean():.3f}' if a.split == 'val' else ''
    print(f'[{tag}] {name}: {acc} ({time.time() - t0:.0f}s)', flush=True)
