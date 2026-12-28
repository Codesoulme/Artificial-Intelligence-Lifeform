"""Active induction of ordered actions from end positions only."""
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
    result={}
    for seed,u in zip(SEEDS,(3761520,4761520)):
        rng=np.random.default_rng(u)
        pool=[encode(spec,a,seq) for n in (2,3) for a in range(2) for seq in product(range(3),repeat=n)]
        rng.shuffle(pool)
        people=rng.choice(64,8,replace=False).tolist()
        test=[]
        for n in range(4,12):
            a=int(rng.integers(2))
            seq=rng.integers(3,size=n).tolist()
            while seq==seq[::-1]:
                seq=rng.integers(3,size=n).tolist()
            test.extend(encode(spec,a,w) for w in (seq,seq[::-1]))
        result[str(seed)]=dict(pool=pool,people=people,test=test,
            random=[rng.choice(len(pool),6,replace=False).tolist() for _ in range(32)])
    return result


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


def decide(matrix,ids,answers,query,turn):
    keep=compatible(matrix,ids,answers)
    if len(keep) and len(set(query[keep]))==1:
        return 6+(int(query[keep[0]])^turn)
    return None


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
