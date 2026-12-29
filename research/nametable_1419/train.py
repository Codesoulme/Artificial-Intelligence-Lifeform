"""Freeze the learned reader. The generator's naming key is for rendering and scoring only."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from textkeys_1414.train import read,save,digest,SEEDS,LEX,resolve,answers,scenario as original_scenario
from wordspan_1418.train import render,features,STYLES

MAIN = 'chosen'
CONDITIONS = ('clean','extra')
METHODS = ('known','chosen','all','rotate','shuffle')
MODES = tuple(s+'_'+m for s in CONDITIONS for m in METHODS)
KINDS = (0,1,2,2)


def scenario(seed):
    return original_scenario(seed+2400000)


def labels(seed):
    rng = np.random.default_rng(40000000+seed)
    pool = [x+y for x in ('没','灯','盘','别','不去','亮','看','忽略','灭') for y in '时馆盘去灯亮灭读查']
    assert len(set(pool))==81
    return [np.asarray(rng.permutation(pool)[:27]).reshape(3,9).tolist() for _ in range(16)]


def questions(seed,roles,names,condition):
    rng = np.random.default_rng(40010000+seed)
    dictionary = {c:(j,k) for j,letters in enumerate(LEX[1]) for k,c in enumerate(letters)}
    actual,novel = [],[]
    for t,line in enumerate(roles):
        for i,row in enumerate(line):
            style = STYLES[int(rng.integers(len(STYLES)))]
            text = render(rng,row,style)
            selected = ({row[0]},{row[1]},{row[2],row[3]})
            parts = []
            for c in text:
                if c not in dictionary:
                    parts.append(c)
                    continue
                j,k = dictionary[c]
                if condition=='extra' and k not in selected[j]:
                    k += 4
                parts.append('「'+names[i][j][k]+'」')
            sentence = ''.join(parts)
            actual.append(sentence)
            if t>=384:
                role = (t+i)%4
                j = KINDS[role]
                old = '「'+names[i][j][row[role]]+'」'
                new = '「'+names[i][j][8]+'」'
                assert sentence.count(old)==1 and new not in sentence
                novel.append(sentence.replace(old,new))
    return actual+novel


def train():
    src = ROOT.parent/'wordspan_1418/results'
    assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
    base = read(src/'fit.json')
    models = {key:{name:m[name] for name in ('lookup','shared','shuffle')} for key,m in base['models'].items()}
    return dict(bank=base['bank'],hazard=.02,rate=.7,floor=.05,models=models)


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
