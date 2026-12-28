"""Flip, withdraw and restore one answer under the same instruction inventory."""
from pathlib import Path
from itertools import product
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
MAIN='live'
ROLES=('上回查实的方位','现在推断的方向')
WORDS='青白赤'


def encode(spec,origin,seq):
    text='从'+ROLES[origin]+'出发，依次执行'+'、'.join(WORDS[i] for i in seq)+'。'
    left,right=text[:-1].split('出发，依次执行')
    f=[left[1:].count(c) for c in spec['alphabet']]+[1]
    start=int(np.argmax(f@np.array(spec['models']['gate']['w'])))
    assert start in (0,1)
    return dict(text=text,start=start,ops=[WORDS.index(c) for c in right.split('、')])


def train():
    spec=archive('attention_1279','fit.json')['extended/normal']
    out={}
    for seed,u in zip(SEEDS,[3761630,4761630]):
        rng=np.random.default_rng(u)
        bank=[encode(spec,a,w) for n in (2,3) for a in (0,1) for w in product(range(3),repeat=n)]
        rng.shuffle(bank)
        matrix=predictions(bank)
        people=rng.choice(64,8,replace=False).tolist()
        lessons=[]
        for p in people:
            ids=[]
            ys=[]
            cut=0
            for _ in range(6):
                j=select(matrix,ids,ys)
                if len(set(matrix[j,compatible(matrix,ids,ys)]))==2:
                    cut=len(ids)+1
                ids.append(j)
                ys.append(teacher(p,bank[j]))
            assert cut and len(compatible(matrix,ids[:cut],ys[:cut-1]+[1-ys[cut-1]]))
            lessons.append(dict(ids=ids[:cut],values=ys[:cut]+[2]*(6-cut),target=cut-1))
        tests=[encode(spec,int(rng.integers(2)),rng.integers(3,size=n).tolist()) for n in range(12,28)]
        out[str(seed)]=dict(bank=bank,people=people,lessons=lessons,tests=tests)
    return out


def predictions(xs):
    candidates=np.arange(64)
    matrix=[]
    for x in xs:
        state=np.full(64,x['start'])
        for op in x['ops']:
            state=(candidates>>(2*op+state))&1
        matrix.append(state)
    return np.array(matrix)


def teacher(person,x):
    start=int(x['text'].startswith('从现在'))
    for op in x['ops']:
        start=(person>>(2*op+start))&1
    return start


def compatible(matrix,ids,answers):
    assert len(ids)==len(answers)
    if not ids:
        return np.arange(64)
    return np.flatnonzero((matrix[ids]==np.array(answers)[:,None]).all(0))


def select(matrix,ids,answers):
    remaining=compatible(matrix,ids,answers)
    spread=abs(2*matrix[:,remaining].sum(1)-len(remaining))
    spread[ids]=1000
    return int(spread.argmin())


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
