"""Shared logic: split, prompts, answer parsing/normalization, code execution, scoring. CPU-only."""
import json, re, subprocess, sys, tempfile, os, zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction

import pandas as pd

# ---------------- split ----------------
def make_split(train, frac=0.25, seed=42):
    """Fixed validation split, stratified by skill. Few-shot examples come only from the rest."""
    val = train.groupby('skill', group_keys=False).sample(frac=frac, random_state=seed)
    return train.drop(val.index), val

# ---------------- answer normalization ----------------
def normalize(s):
    """Canonical format: 1220 | 17.7 | 9/10 (lowest terms). None if not a number."""
    if s is None:
        return None
    s = re.sub(r'[\s\u00a0\u202f]', '', str(s)).replace(',', '.').rstrip('.')
    try:
        if '/' in s:
            a, b = s.split('/')
            v = Fraction(a) / Fraction(b)
            return str(v.numerator) if v.denominator == 1 else f'{v.numerator}/{v.denominator}'
        d = Decimal(s)
    except (ValueError, ArithmeticError):
        return None
    if d == d.to_integral_value():
        return str(int(d))
    if -d.as_tuple().exponent > 9:  # float noise from code, e.g. 9.000000000000002
        d = round(d, 9)
        if d == d.to_integral_value():
            return str(int(d))
    return format(d.normalize(), 'f')

NUM = r'\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?(?:\s*/\s*\d+)?'

def extract_answer(text):
    """First number after the last 'Відповідь', else the last number in the text."""
    if not text:
        return None
    t = re.sub(r'\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}', r'\1/\2', text)
    t = t.replace('\\,', '').replace('*', '').replace('$', '')
    i = t.lower().rfind('відповідь')
    if i >= 0:
        nums = re.findall(NUM, t[i:i + 150])
        if nums:
            return normalize(nums[0])
    nums = re.findall(NUM, t)
    return normalize(nums[-1]) if nums else None

# ---------------- tool use: execute model-written code ----------------
def extract_code(text):
    m = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text or '', flags=re.S)
    if m:
        return m[-1]
    return text if text and 'print' in text else None

def run_code(code, timeout=5):
    """Run code in a separate interpreter; answer = last non-empty stdout line. Returns (answer, error)."""
    if not code:
        return None, 'no_code'
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(code)
    try:
        r = subprocess.run([sys.executable, '-I', f.name], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, 'timeout'
    finally:
        os.unlink(f.name)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    if r.returncode != 0 or not lines:
        return None, (r.stderr.strip().splitlines() or ['no_output'])[-1][:200]
    nums = re.findall(NUM, lines[-1].replace('*', ''))
    return (normalize(nums[-1]), None) if nums else (None, 'no_number')

def run_codes(texts, workers=4):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda t: run_code(extract_code(t)), texts))

# ---------------- prompts ----------------
FMT = ('В останньому рядку напиши «Відповідь: <число>» — лише число, без одиниць виміру. '
       'Десятковий дріб пиши з крапкою (17.7), звичайний дріб — як a/b у нескоротному вигляді (9/10).')

def task(row):
    return f'Тема: {row["skill_title"]}\nЗадача: {row["statement"]}'

PROMPTS = {
    'zero_shot': lambda r: f'Розв\'яжи задачу. Не пиши пояснень, лише один рядок «Відповідь: <число>». '
                           f'Десятковий дріб пиши з крапкою, звичайний — як a/b.\n\n{task(r)}',
    'cot': lambda r: f'Розв\'яжи задачу крок за кроком. Обчислюй уважно; великі числа додавай, віднімай і множ '
                     f'стовпчиком, по розрядах. {FMT}\n\n{task(r)}',
    'plan_solve': lambda r: f'Спершу склади план: що відомо, що треба знайти і які дії виконати. Потім виконай план '
                            f'крок за кроком, записуючи кожне обчислення, і перевір результат (наприклад, оберненою '
                            f'дією). {FMT}\n\n{task(r)}',
    'tool_code': lambda r: 'Напиши коротку програму на Python, яка розв\'язує задачу і в кінці друкує відповідь '
                           'одним print(). Не обчислюй у голові — усі обчислення має робити Python. '
                           'Для звичайних дробів використовуй fractions.Fraction. Для округлення не використовуй '
                           'round() (вона округлює .5 до парного) — округлюй через цілочисельне ділення. '
                           'Друкуй лише число без одиниць. Код помісти в блок ```python```.\n\n' + task(r),
}

def fewshot_answer(ex):
    hints = json.loads(ex['hints'])
    steps = json.loads(ex['steps'])
    s = hints[1] if len(hints) > 1 else (hints[0] if hints else '')
    if steps:
        s += f'\nПроміжний результат: {", ".join(map(str, steps))}.'
    return f'{s}\nВідповідь: {ex["answer"]}'

def build_conv(base, row, pool, k=3):
    """Chat conversation for one problem. fewshot_cot: k same-skill examples from the non-val pool as prior turns."""
    if base == 'fewshot_cot':
        conv = []
        same = pool[pool.skill == row['skill']]
        for _, ex in same.sample(min(k, len(same)), random_state=zlib.crc32(row['id'].encode())).iterrows():  # stable seed (hash() is salted)
            conv += [{'role': 'user', 'content': PROMPTS['cot'](ex)},
                     {'role': 'assistant', 'content': fewshot_answer(ex)}]
        return conv + [{'role': 'user', 'content': PROMPTS['cot'](row)}]
    return [{'role': 'user', 'content': PROMPTS[base](row)}]

# name -> (prompt base, kind, n samples, temperature, max_tokens). Ordered cheap -> expensive (deadline cuts the tail).
STRATEGIES = {
    'zero_shot':    ('zero_shot',   'text', 1, 0.0, 48),
    'cot':          ('cot',         'text', 1, 0.0, 768),
    'fewshot_cot':  ('fewshot_cot', 'text', 1, 0.0, 768),
    'plan_solve':   ('plan_solve',  'text', 1, 0.0, 1024),
    'tool_code':    ('tool_code',   'code', 1, 0.0, 512),
    'tool_code_sc': ('tool_code',   'code', 5, 0.7, 512),
    'cot_sc':       ('cot',         'text', 5, 0.7, 768),
}

# ---------------- scoring ----------------
def vote(answers):
    c = Counter(a for a in answers if a is not None)
    return c.most_common(1)[0][0] if c else None

def error_type(row):
    pred, gold = row['pred'], row.get('gold')
    if pred == gold:
        return 'correct'
    if pred is None:
        return 'code_error' if row.get('kind') == 'code' else 'no_answer'
    if Fraction(pred) == Fraction(gold):
        return 'format'
    for e in json.loads(row.get('typical_errors') or '[]'):
        if normalize(e.get('value')) == pred:
            return 'typical:' + e['id']
    return 'other_wrong'
