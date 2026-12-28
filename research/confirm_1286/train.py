"""Freeze T1285 language decisions before receiving any feedback."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from livewrite_1285.train import train as base_routes,SEEDS,save,read,digest,previous,parent

MAIN='revision'
ARMS=('oracle','explicit','silent','blind','global','value','fallback',MAIN)
# Positive numbers select a one-based T1285 prompt. Negative numbers
# refer to the original question, not to its intended address.
SCRIPT=[
    (8,2),(-1,None),(11,3),(10,0),(-3,None),
    (8,1),(10,2),(-6,None),(11,0),(12,1),(12,3),(-9,None),
    (8,0),(10,2),(-13,None),(12,2),(11,1),(-17,None),
    (10,0),(12,3),(8,1),(-21,None),(-1,None),
    (8,2),(11,1),(-25,None),(-24,None),(-25,None),(3,0),
    (8,0),(8,3),(-31,None),(-30,None)]
MUTE=21


def train():
    old=base_routes()
    result={}
    for offset,seed in enumerate(map(str,SEEDS)):
        stream=[]
        for code,value in SCRIPT:
            if code>0:
                r=old[seed][code-1]
                stream.append(dict(prompt=code,text=r['text'],value=(value+offset)%4,
                                   shared=r['choices']['shared'],contains=r['choices']['contains']))
            else:
                stream.append(dict(reply=-code,value=stream[-code-1]['value']))
        result[seed]=stream
    return result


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
    print('Locked write decisions',len(result))
