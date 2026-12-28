"""Build causal histories for faults before query selection and edits after storage."""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from askstate_1389.train import original,previous,episode,SIDES,replay
from opmatch_1388.train import predict

MAIN = 'joint'
MODES = (MAIN,'early','late','random','silent','legacy')
KINDS = ('clean','feedback','storage','review','original','edited')
ARCHIVE = ROOT.parent/'askstate_1389/results'


def read_archive(name):
    assert digest(ARCHIVE/name)==read(ARCHIVE/'records.json')[name]
    return read(ARCHIVE/name)


def simulate(j,votes,world,turn=-1,offset=0):
    values = []
    for t in range(6):
        q = replay(votes,values)['question']
        value = (t+j)%4 if q is None else votes[world][q]
        values.append((value+offset)%4 if t==turn else value)
    return values


def cases(j,votes):
    result = []
    for world in range(len(votes)):
        clean = simulate(j,votes,world)
        result.append([world,'clean',-1,0,clean])
        length = len(replay(votes,clean)['log'])
        for t in range(6):
            for delta in (1,2,3):
                if t<length:
                    result.append([world,'feedback',t,delta,simulate(j,votes,world,t,delta)])
                edited = clean.copy()
                edited[t] = (edited[t]+delta)%4
                result.append([world,'storage',t,delta,edited])
                if t<3:
                    result.append([world,'review',t,delta,clean])
    return result


def key(values):
    return ''.join(map(str,values))


def prepare(j,r):
    trials = cases(j,r['votes'])
    support = {}
    for world,kind,_,_,values in trials:
        if kind=='review':
            continue
        x = support.setdefault(key(values),[0]*len(r['votes']))
        x[world] |= {'clean':1,'feedback':2,'storage':4}[kind]
    return dict(source=r,trials=trials,support=support)


def train():
    return dict(streams=[prepare(j,r) for j,r in enumerate(read_archive('fit.json')['records'])])


def menu(seed,j,record):
    index = record['index']
    rng = np.random.default_rng(9719000+seed+j)
    layout = original(index%12)[1]
    items = []
    for _ in range(256):
        raw = rng.integers(0,4,24)
        raw[12:] %= 2
        while raw[1]==index%4:
            raw[1] = rng.integers(4)
        state = np.empty_like(raw)
        state[layout] = raw
        op = int(rng.integers(12,24))
        a,b = rng.permutation(12)[:2]
        items.append([*state,op,a,b])
    tables = np.asarray(record['tables'],int).reshape(-1,24)
    return predict(tables,np.asarray(items),np.array([0,1,0,0]))


def archived(seed,j,r,raw):
    truth = (episode if j else previous)(r['index'])[0][SIDES.index(r['side'])].tolist()
    k = r['tables'].index(truth) if truth in r['tables'] else -1
    def extract(step):
        return np.array(step['reads'][j]['score'])[:6].sum(1).argmax(1).tolist()
    return [[k,kind,-1,0,extract(step)] for kind,step in
            [('original',raw['steps'][-1]),('edited',raw['branch'])]]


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
