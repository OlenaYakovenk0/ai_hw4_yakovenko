"""Majority vote over submissions made by the models (no answers computed here). Tie -> the first file wins.
Usage: python vote.py out.csv best.csv second.csv third.csv"""
import sys
from collections import Counter
import pandas as pd

def vote(row):
    c = Counter(a for a in row if a != '0')  # '0' = model gave no answer
    if not c:
        return '0'
    top = max(c.values())
    return next(a for a in row if c.get(a) == top)

if __name__ == '__main__':
    out, *files = sys.argv[1:]
    subs = [pd.read_csv(f, dtype=str).set_index('id').answer for f in files]
    df = pd.concat(subs, axis=1)
    assert len(df) == 3561 and not df.isna().any().any(), 'files must cover the same 3561 ids'
    order = pd.read_csv(files[0], dtype=str).id
    pd.DataFrame({'id': order, 'answer': df.loc[order].apply(lambda r: vote(list(r)), axis=1).values}).to_csv(out, index=False)
    print('changed vs first file:', (df.loc[order].iloc[:, 0].values != pd.read_csv(out, dtype=str).answer.values).sum())
