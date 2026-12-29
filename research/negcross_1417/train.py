"""Cross the negative prefix and suffix, with matched correct readings and fixed weights."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from textkeys_1414.train import (read,save,digest,SEEDS,LEX,ROOM,LAMP,resolve,
                                answers,distractor,scenario as original_scenario)
from newpairs_1415.train import features

MAIN = 'ramp'
TAILS = {'read':'时读','look':'就查','long':'时去读'}
STYLES = tuple(k+polarity for k in TAILS for polarity in ('0','1'))
METHODS = (MAIN,'remove','frozen','no_neg','no_tail')
MODES = tuple(s+'_'+m for s in STYLES for m in METHODS)


def scenario(seed):
    return original_scenario(seed+1300000)


def render(rng,roles,kind):
    room,lamp,off,on = map(int,roles)
    assert off!=on
    rx,lx,px = LEX[1]
    styles = rng.integers(2,size=2)
    place = ROOM[styles[0]].format(rx[room],rx[distractor(rng,{room})])
    light = LAMP[styles[1]].format(lx[lamp],lx[distractor(rng,{lamp})])
    negative = kind.endswith('1')
    names = (on,off) if negative else (off,on)
    prefix = '没' if negative else ''
    pans = [prefix+phase+TAILS[kind[:-1]]+px[index]+'盘' for phase,index in zip('灭亮',names)]
    pans.append('跳过'+px[distractor(rng,{off,on})]+'盘')
    rng.shuffle(pans)
    intro = [place,light]
    rng.shuffle(intro)
    return '。'.join(intro+['，'.join(pans)])+'。'


def train():
    src = ROOT.parent/'priorramp_1416/results'
    assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
    base = read(src/'fit.json')
    models = {}
    for seed,model in base['models'].items():
        w = np.array(model['ramp']['weights'])
        minus_neg = w.copy()
        minus_tail = w.copy()
        offset = 10*(len(model['vocab'])+1)+1
        for j,term in enumerate(model['params']):
            if len(term.split(':',1)[1])==2:
                w[:,offset+j] = 0
                if '没' in term:
                    minus_neg[:,offset+j] = 0
                if '就' in term:
                    minus_tail[:,offset+j] = 0
        models[seed] = dict(vocab=model['vocab'],params=model['params'],ramp=model['ramp'],
                            remove=dict(weights=w.tolist()),frozen=model['frozen'],
                            no_neg=dict(weights=minus_neg.tolist()),no_tail=dict(weights=minus_tail.tolist()))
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
