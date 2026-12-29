"""Identify archived false selections without giving the target to the question planner."""
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS

MAIN = 'deep'
MODES = ('deep','flat','random')
BUDGETS = (3,6,9,12,18,24,63)


def archive(name):
    root = ROOT.parent/'absentmap_1392/results'
    assert digest(root/name)==read(root/'records.json')[name]
    return read(root/name)


def train():
    inputs = archive('fit.json')['panels']
    batches = {}
    for seed in SEEDS:
        number = str(seed)
        log = archive(number+'.json.gz')['output']
        selected = []
        for j,rows in enumerate(log):
            for k,item in enumerate(rows):
                true = inputs[number][j]['tables'][k]
                group = item['expand']
                if true in group['options']:
                    continue
                pick = group['paths']['missing'][0][3]
                assert pick>=0 and group['options'][pick]!=true
                selected.append(dict(stream=j,within=k,proposal=group['options'][pick]))
        assert len(selected)==23
        batches[number] = selected
    return dict(batches=batches)


def variants(table):
    alternatives = [table]
    for a,b in combinations(range(12,24),2):
        altered = table.copy()
        altered[a],altered[b] = table[b],table[a]
        alternatives.append(altered)
    return np.array(alternatives)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked instructions',len(result))
